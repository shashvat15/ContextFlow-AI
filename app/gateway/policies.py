from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Protocol
from uuid import uuid4


class GatewayTokenLimiter(Protocol):
    def consume(self, *, team_id: str, user_id: str, tokens: int) -> bool: ...


@dataclass(slots=True)
class _TokenBucket:
    tokens: float
    updated_at: float


class LocalTokenBucketLimiter:
    """Process-local token buckets for development without Redis."""

    def __init__(self, *, capacity: int, refill_per_second: float):
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self._buckets: dict[str, _TokenBucket] = {}
        self._lock = Lock()

    def consume(self, *, team_id: str, user_id: str, tokens: int) -> bool:
        if tokens < 1 or tokens > self.capacity:
            return False
        now = time.monotonic()
        with self._lock:
            team_key = f"team:{team_id}"
            user_key = f"user:{team_id}:{user_id}"
            team_bucket = self._buckets.setdefault(team_key, _TokenBucket(float(self.capacity), now))
            user_bucket = self._buckets.setdefault(user_key, _TokenBucket(float(self.capacity), now))
            self._refill(team_bucket, now)
            self._refill(user_bucket, now)
            if team_bucket.tokens < tokens or user_bucket.tokens < tokens:
                return False
            team_bucket.tokens -= tokens
            user_bucket.tokens -= tokens
            return True

    def _refill(self, bucket: _TokenBucket, now: float) -> None:
        bucket.tokens = min(
            float(self.capacity),
            bucket.tokens + max(0, now - bucket.updated_at) * self.refill_per_second,
        )
        bucket.updated_at = now


_REDIS_TOKEN_BUCKET_LUA = """
local now = tonumber(ARGV[1])
local cost = tonumber(ARGV[2])
local capacity = tonumber(ARGV[3])
local refill = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])
local function current(key)
    local values = redis.call('HMGET', key, 'tokens', 'updated')
    local tokens = tonumber(values[1]) or capacity
    local updated = tonumber(values[2]) or now
    tokens = math.min(capacity, tokens + math.max(0, now - updated) * refill)
    return tokens
end
local team_tokens = current(KEYS[1])
local user_tokens = current(KEYS[2])
local allowed = team_tokens >= cost and user_tokens >= cost
if allowed then
    team_tokens = team_tokens - cost
    user_tokens = user_tokens - cost
end
redis.call('HSET', KEYS[1], 'tokens', team_tokens, 'updated', now)
redis.call('HSET', KEYS[2], 'tokens', user_tokens, 'updated', now)
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
return allowed and 1 or 0
"""


class RedisTokenBucketLimiter:
    """Atomic shared team and user token buckets backed by Redis Lua."""

    def __init__(self, redis_client, *, capacity: int, refill_per_second: float, prefix: str = "contextflow"):
        self.redis = redis_client
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.prefix = prefix

    def consume(self, *, team_id: str, user_id: str, tokens: int) -> bool:
        if tokens < 1 or tokens > self.capacity:
            return False
        ttl = max(1, math.ceil(self.capacity / self.refill_per_second) * 2)
        try:
            result = self.redis.eval(
                _REDIS_TOKEN_BUCKET_LUA,
                2,
                f"{self.prefix}:rate:team:{team_id}",
                f"{self.prefix}:rate:user:{team_id}:{user_id}",
                time.time(),
                tokens,
                self.capacity,
                self.refill_per_second,
                ttl,
            )
        except Exception as exc:
            raise RateLimiterUnavailable("Redis token limiter could not be reached") from exc
        return bool(result)


class RateLimiterUnavailable(RuntimeError):
    pass


class SpendLimitExceeded(RuntimeError):
    pass


class SpendLedger(Protocol):
    def reserve(
        self,
        *,
        team_id: str,
        user_id: str,
        team_limit: float,
        user_limit: float,
        estimated_cost_usd: float,
    ) -> str: ...

    def charge(
        self,
        *,
        team_id: str,
        user_id: str,
        cost_usd: float,
        team_limit: float,
        user_limit: float,
        provider: str,
        model: str,
        reservation_id: str,
    ) -> None: ...

    def release(self, reservation_id: str) -> None: ...

    def snapshot(self) -> dict: ...


class InMemorySpendLedger:
    """Non-durable spend ledger for unit tests and isolated development."""

    def __init__(self):
        self._rows: list[tuple[str, str, float, str, str]] = []
        self._reservations: dict[str, tuple[str, str, float]] = {}
        self._lock = Lock()

    def _totals(self, team_id: str, user_id: str) -> tuple[float, float]:
        team = sum(row[2] for row in self._rows if row[0] == team_id)
        user = sum(row[2] for row in self._rows if row[0] == team_id and row[1] == user_id)
        return team, user

    def reserve(self, *, team_id, user_id, team_limit, user_limit, estimated_cost_usd) -> str:
        with self._lock:
            team, user = self._totals(team_id, user_id)
            team_reserved = sum(row[2] for row in self._reservations.values() if row[0] == team_id)
            user_reserved = sum(
                row[2]
                for row in self._reservations.values()
                if row[0] == team_id and row[1] == user_id
            )
            if team + team_reserved + estimated_cost_usd > team_limit:
                raise SpendLimitExceeded("team spend budget has been exhausted")
            if user + user_reserved + estimated_cost_usd > user_limit:
                raise SpendLimitExceeded("user spend budget has been exhausted")
            reservation_id = str(uuid4())
            self._reservations[reservation_id] = (team_id, user_id, estimated_cost_usd)
            return reservation_id

    def charge(
        self, *, team_id, user_id, cost_usd, team_limit, user_limit, provider, model, reservation_id
    ) -> None:
        with self._lock:
            team, user = self._totals(team_id, user_id)
            reservation = self._reservations.pop(reservation_id, None)
            team_reserved = sum(row[2] for row in self._reservations.values() if row[0] == team_id)
            user_reserved = sum(
                row[2]
                for row in self._reservations.values()
                if row[0] == team_id and row[1] == user_id
            )
            if reservation is None or reservation[:2] != (team_id, user_id):
                raise SpendLimitExceeded("spend reservation is missing or invalid")
            if team + team_reserved + cost_usd > team_limit:
                raise SpendLimitExceeded("completion would exceed the team spend budget")
            if user + user_reserved + cost_usd > user_limit:
                raise SpendLimitExceeded("completion would exceed the user spend budget")
            self._rows.append((team_id, user_id, cost_usd, provider, model))

    def release(self, reservation_id: str) -> None:
        with self._lock:
            self._reservations.pop(reservation_id, None)

    def snapshot(self) -> dict:
        with self._lock:
            teams: dict[str, float] = {}
            users: dict[str, float] = {}
            for team_id, user_id, cost, _, _ in self._rows:
                teams[team_id] = teams.get(team_id, 0.0) + cost
                key = f"{team_id}:{user_id}"
                users[key] = users.get(key, 0.0) + cost
            reserved_team: dict[str, float] = {}
            reserved_user: dict[str, float] = {}
            for team_id, user_id, cost in self._reservations.values():
                reserved_team[team_id] = reserved_team.get(team_id, 0.0) + cost
                key = f"{team_id}:{user_id}"
                reserved_user[key] = reserved_user.get(key, 0.0) + cost
        return {
            "spend_usd_by_team": teams,
            "spend_usd_by_user": users,
            "reserved_usd_by_team": reserved_team,
            "reserved_usd_by_user": reserved_user,
        }


class SqliteSpendLedger:
    """Durable local spend ledger; writes are serialized with SQLite transactions."""

    def __init__(self, database_path: str | Path):
        self.database_path = str(database_path)
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS gateway_spend (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    team_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    cost_usd REAL NOT NULL CHECK(cost_usd >= 0),
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_gateway_spend_team ON gateway_spend(team_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_gateway_spend_user ON gateway_spend(team_id, user_id)"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS gateway_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    cost_usd REAL NOT NULL CHECK(cost_usd >= 0),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _spent(self, connection: sqlite3.Connection, team_id: str, user_id: str) -> tuple[float, float]:
        team = connection.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS spent FROM gateway_spend WHERE team_id = ?",
            (team_id,),
        ).fetchone()["spent"]
        user = connection.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS spent FROM gateway_spend WHERE team_id = ? AND user_id = ?",
            (team_id, user_id),
        ).fetchone()["spent"]
        return float(team), float(user)

    def _reserved(
        self,
        connection: sqlite3.Connection,
        team_id: str,
        user_id: str,
        excluding: str | None = None,
    ) -> tuple[float, float]:
        suffix = " AND reservation_id != ?" if excluding else ""
        params = (team_id, excluding) if excluding else (team_id,)
        team = connection.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS reserved FROM gateway_reservations "
            "WHERE team_id = ? AND created_at >= datetime('now','-10 minutes')" + suffix,
            params,
        ).fetchone()["reserved"]
        user_params = (team_id, user_id, excluding) if excluding else (team_id, user_id)
        user = connection.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS reserved FROM gateway_reservations "
            "WHERE team_id = ? AND user_id = ? AND created_at >= datetime('now','-10 minutes')" + suffix,
            user_params,
        ).fetchone()["reserved"]
        return float(team), float(user)

    def reserve(self, *, team_id, user_id, team_limit, user_limit, estimated_cost_usd) -> str:
        if not math.isfinite(estimated_cost_usd) or estimated_cost_usd < 0:
            raise ValueError("estimated cost must be finite and non-negative")
        reservation_id = str(uuid4())
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM gateway_reservations WHERE created_at < datetime('now','-10 minutes')"
            )
            team_spend, user_spend = self._spent(connection, team_id, user_id)
            team_reserved, user_reserved = self._reserved(connection, team_id, user_id)
            if team_spend + team_reserved + estimated_cost_usd > team_limit:
                raise SpendLimitExceeded("team spend budget has been exhausted")
            if user_spend + user_reserved + estimated_cost_usd > user_limit:
                raise SpendLimitExceeded("user spend budget has been exhausted")
            connection.execute(
                "INSERT INTO gateway_reservations(reservation_id,team_id,user_id,cost_usd) VALUES(?,?,?,?)",
                (reservation_id, team_id, user_id, estimated_cost_usd),
            )
        return reservation_id

    def charge(
        self,
        *,
        team_id: str,
        user_id: str,
        cost_usd: float,
        team_limit: float,
        user_limit: float,
        provider: str,
        model: str,
        reservation_id: str,
    ) -> None:
        if not math.isfinite(cost_usd) or cost_usd < 0:
            raise ValueError("cost_usd must be finite and non-negative")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            reservation = connection.execute(
                "SELECT team_id,user_id FROM gateway_reservations WHERE reservation_id = ? "
                "AND created_at >= datetime('now','-10 minutes')",
                (reservation_id,),
            ).fetchone()
            if reservation is None or (reservation["team_id"], reservation["user_id"]) != (team_id, user_id):
                raise SpendLimitExceeded("spend reservation is missing or invalid")
            team_spend, user_spend = self._spent(connection, team_id, user_id)
            team_reserved, user_reserved = self._reserved(connection, team_id, user_id, reservation_id)
            if team_spend + team_reserved + cost_usd > team_limit:
                raise SpendLimitExceeded("completion would exceed the team spend budget")
            if user_spend + user_reserved + cost_usd > user_limit:
                raise SpendLimitExceeded("completion would exceed the user spend budget")
            connection.execute(
                "DELETE FROM gateway_reservations WHERE reservation_id = ?", (reservation_id,)
            )
            connection.execute(
                "INSERT INTO gateway_spend(team_id,user_id,cost_usd,provider,model) VALUES(?,?,?,?,?)",
                (team_id, user_id, cost_usd, provider, model),
            )

    def release(self, reservation_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM gateway_reservations WHERE reservation_id = ?", (reservation_id,)
            )

    def snapshot(self) -> dict:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT team_id, user_id, SUM(cost_usd) AS cost_usd FROM gateway_spend GROUP BY team_id, user_id"
            ).fetchall()
            reservations = connection.execute(
                "SELECT team_id,user_id,SUM(cost_usd) AS cost_usd FROM gateway_reservations "
                "WHERE created_at >= datetime('now','-10 minutes') GROUP BY team_id,user_id"
            ).fetchall()
        teams: dict[str, float] = {}
        users: dict[str, float] = {}
        reserved_teams: dict[str, float] = {}
        reserved_users: dict[str, float] = {}
        for row in rows:
            teams[row["team_id"]] = teams.get(row["team_id"], 0.0) + float(row["cost_usd"])
            users[f"{row['team_id']}:{row['user_id']}"] = float(row["cost_usd"])
        for row in reservations:
            reserved_teams[row["team_id"]] = float(row["cost_usd"])
            reserved_users[f"{row['team_id']}:{row['user_id']}"] = float(row["cost_usd"])
        return {
            "spend_usd_by_team": teams,
            "spend_usd_by_user": users,
            "reserved_usd_by_team": reserved_teams,
            "reserved_usd_by_user": reserved_users,
        }


@dataclass(frozen=True, slots=True)
class ModelRoute:
    complexity: str
    model: str


class ModelRouter:
    """Small, explainable routing policy for routine and complex requests."""

    _COMPLEX_MARKERS = (
        "analyze",
        "compare",
        "design",
        "investigate",
        "multi-step",
        "plan",
        "reason through",
        "trade-offs",
    )

    def __init__(self, *, simple_model: str, complex_model: str):
        if not simple_model.strip() or not complex_model.strip():
            raise ValueError("both simple and complex models must be configured")
        self.simple_model = simple_model
        self.complex_model = complex_model

    def route(
        self,
        *,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        requested: str = "auto",
        complexity: str | None = None,
    ) -> ModelRoute:
        if requested != "auto":
            if requested not in {self.simple_model, self.complex_model}:
                raise ValueError("requested model is not in the configured simple/complex routes")
            inferred = "complex" if requested == self.complex_model else "simple"
        elif complexity in {"simple", "complex"}:
            inferred = complexity
        else:
            content = " ".join(message.get("content", "") for message in messages).lower()
            estimated_input_tokens = sum(len(message.get("content", "")) for message in messages) // 4
            inferred = (
                "complex"
                if max_tokens > 1200
                or estimated_input_tokens > 4000
                or any(marker in content for marker in self._COMPLEX_MARKERS)
                else "simple"
            )
        return ModelRoute(inferred, self.complex_model if inferred == "complex" else self.simple_model)
