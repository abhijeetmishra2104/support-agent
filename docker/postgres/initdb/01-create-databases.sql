-- Runs once, when the data volume is first initialised (as the postgres superuser).
-- One Postgres server holds both services' databases; each service owns its own schema
-- and migrations. The pgvector extension is created by the agent's migrations (feature 06).

-- Each service connects as its own role, not as the superuser, so a bug or injection in
-- one service can reach only that service's data. The passwords are local-development
-- values, like postgres/postgres: the port is bound to loopback.
CREATE ROLE store LOGIN PASSWORD 'store';
CREATE ROLE agent LOGIN PASSWORD 'agent';

-- Owning its database lets each role run its own migrations in the public schema
-- (Postgres 15+ gives CREATE on public only to the database owner).
CREATE DATABASE store OWNER store;
CREATE DATABASE agent OWNER agent;

-- By default every role may connect to every database. Revoking that leaves each database
-- reachable only by its owner (owners keep CONNECT through their implicit privileges) and
-- the superuser, so `agent` cannot open `store` and `store` cannot open `agent`.
REVOKE CONNECT ON DATABASE agent FROM PUBLIC;
REVOKE CONNECT ON DATABASE store FROM PUBLIC;
