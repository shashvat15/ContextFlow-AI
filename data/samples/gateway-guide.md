# Sample public-style documentation for local ingestion experiments

## Rate limits

A token bucket supports short bursts and refills at a configured rate. The gateway should return a clear retry response when a team has no tokens available.

## Budget controls

A team budget is checked before accepting additional estimated spend. Cost and provider price settings must be configurable because provider prices can change.
