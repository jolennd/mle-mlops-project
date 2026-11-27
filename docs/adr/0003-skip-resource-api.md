# ADR 3: Skip the resource API
Status: accepted
Context: There is no database and no entity to create, read or update. The brief needs only a prediction endpoint.
Decision: No resource API. The only endpoints are prediction, health and metrics.
Consequences: The database axis stays at later. Add a new ADR before any stored resource is introduced.
