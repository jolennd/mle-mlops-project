# ADR 4: Skip containers
Status: accepted
Context: The project runs on one laptop. Containers are optional in the brief. Monitoring tools can run as local processes bound to 127.0.0.1.
Decision: No container image and no container-based deploy.
Consequences: The deploy axis stays at later. Monitoring services are started locally. Add a new ADR if containers are introduced, including how they reach the MLflow server and keep ports on 127.0.0.1.
