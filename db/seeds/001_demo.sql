-- Exactly the published 900 vs 300 fixture plus two months of order dates.
INSERT INTO demo.customers (id, tier) VALUES (1, 'Gold'), (2, 'Gold')
    ON CONFLICT (id) DO NOTHING;
INSERT INTO demo.orders (id, customer_id, amount, status, order_date) VALUES
    (1, 1, 100, 'Completed', '2025-01-10'),
    (2, 1, 200, 'Completed', '2025-02-10'),
    (3, 2, 500, 'Completed', '2025-02-20'),
    (4, 1, 400, 'Cancelled', '2025-01-15')
    ON CONFLICT (id) DO NOTHING;
INSERT INTO demo.support_tickets (id, customer_id, resolved) VALUES
    (1, 1, false), (2, 1, false), (3, 1, false), (4, 2, true)
    ON CONFLICT (id) DO NOTHING;
