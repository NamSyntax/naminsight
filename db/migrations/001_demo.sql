-- For a dedicated demo cluster only. Do not install in a user's application database.
DO $$
BEGIN
    IF current_database() <> 'naminsight_demo' THEN
        RAISE EXCEPTION 'Refusing to install the demo in this database';
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'naminsight_reader') THEN
        CREATE ROLE naminsight_reader;
    END IF;
END $$;

\getenv reader_password NAMINSIGHT_READER_PASSWORD
ALTER ROLE naminsight_reader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
    NOREPLICATION NOBYPASSRLS NOINHERIT PASSWORD :'reader_password';
ALTER ROLE naminsight_reader SET search_path = pg_catalog, analytics;
ALTER ROLE naminsight_reader SET default_transaction_read_only = on;

REVOKE ALL ON DATABASE naminsight_demo FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE naminsight_demo TO naminsight_reader;

CREATE SCHEMA IF NOT EXISTS demo;
CREATE TABLE IF NOT EXISTS demo.customers (
    id integer PRIMARY KEY,
    tier text NOT NULL CHECK (tier IN ('Silver', 'Gold', 'Platinum'))
);
CREATE TABLE IF NOT EXISTS demo.orders (
    id integer PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES demo.customers,
    amount integer NOT NULL CHECK (amount >= 0),
    status text NOT NULL CHECK (status IN ('Completed', 'Cancelled', 'Pending')),
    order_date date NOT NULL
);
CREATE TABLE IF NOT EXISTS demo.support_tickets (
    id integer PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES demo.customers,
    resolved boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_by_date ON demo.orders (order_date);
CREATE INDEX IF NOT EXISTS orders_by_month ON demo.orders
    ((DATE_TRUNC('month', order_date::timestamp)::date));
CREATE INDEX IF NOT EXISTS open_by_customer ON demo.support_tickets (customer_id)
    WHERE NOT resolved;

CREATE SCHEMA IF NOT EXISTS analytics;
CREATE OR REPLACE VIEW analytics.customers AS
    SELECT id, tier FROM demo.customers;
CREATE OR REPLACE VIEW analytics.orders AS
    SELECT id, customer_id, amount, status, order_date FROM demo.orders;
CREATE OR REPLACE VIEW analytics.support_tickets AS
    SELECT id, customer_id, resolved FROM demo.support_tickets;

REVOKE ALL ON SCHEMA demo FROM PUBLIC, naminsight_reader;
REVOKE ALL ON ALL TABLES IN SCHEMA demo FROM PUBLIC, naminsight_reader;
REVOKE ALL ON SCHEMA analytics FROM PUBLIC, naminsight_reader;
REVOKE ALL ON ALL TABLES IN SCHEMA analytics FROM PUBLIC, naminsight_reader;
GRANT USAGE ON SCHEMA analytics TO naminsight_reader;
GRANT SELECT ON analytics.customers, analytics.orders, analytics.support_tickets
    TO naminsight_reader;
