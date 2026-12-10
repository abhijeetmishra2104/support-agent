-- Runs once, when the data volume is first initialised (as the postgres superuser).
-- One Postgres server holds both services' databases; each service owns its own schema
-- and migrations. The pgvector extension is created by the agent's migrations (feature 06).

-- The backend connects as `store`, not as the superuser, so a bug or injection in the
-- store can reach only the store's data. The password is a local-development value, like
-- postgres/postgres: the port is bound to loopback.
CREATE ROLE store LOGIN PASSWORD 'store';

-- Owning the database lets `store` run its own migrations in the public schema
-- (Postgres 15+ gives CREATE on public only to the database owner).
CREATE DATABASE store OWNER store;
CREATE DATABASE agent;

-- By default every role may connect to every database. Only the agent's own role (and
-- the superuser) should reach the agent database.
REVOKE CONNECT ON DATABASE agent FROM PUBLIC;
