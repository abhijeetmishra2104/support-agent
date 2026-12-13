-- Runs once, after 01-create-databases.sql, when the data volume is first initialised (as
-- the postgres superuser).
-- The agent stores memory embeddings in a pgvector column. pgvector is not a trusted
-- extension, so only a superuser can create it, and the agent's migrations run as the
-- least-privilege `agent` role. The migration repeats this with IF NOT EXISTS, which skips
-- without a privilege check once the extension is here. The test database is created by
-- the tests as the superuser, so its migration creates the extension itself.
-- An existing volume needs this once by hand:
--   docker compose exec db psql -U postgres -d agent -c 'CREATE EXTENSION IF NOT EXISTS vector'
\connect agent
CREATE EXTENSION IF NOT EXISTS vector;
