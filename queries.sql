-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY
    monthly_charges_inr DESC,
    subscriber_id ASC
LIMIT 10 OFFSET 5;


-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(
        100.0 * SUM(s.churned) / COUNT(s.subscriber_id),
        2
    ) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s
    ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;


-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s
    ON s.plan_id = p.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY p.plan_id;


-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t
    ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;


-- name: q05_set_operations
WITH
billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE LOWER(category) = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE LOWER(category) = 'router'
),
union_all_ids AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),
union_ids AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),
intersect_ids AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),
billing_only_ids AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)
SELECT
    (SELECT COUNT(*) FROM union_all_ids) AS n_union_all,
    (SELECT COUNT(*) FROM union_ids) AS n_union,
    (SELECT COUNT(*) FROM intersect_ids) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_ids) AS n_billing_only;


-- name: q06_slow_billing_subscribers
WITH
billing_ticket_averages AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE LOWER(category) = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
overall_billing_average AS (
    SELECT AVG(resolution_hours) AS overall_avg_hours
    FROM tickets
    WHERE LOWER(category) = 'billing'
      AND resolution_hours IS NOT NULL
)
SELECT
    b.subscriber_id,
    b.n_tickets,
    ROUND(b.avg_hours, 2) AS avg_hours
FROM billing_ticket_averages AS b
WHERE b.avg_hours > (
    SELECT overall_avg_hours
    FROM overall_billing_average
)
ORDER BY
    b.avg_hours DESC,
    b.subscriber_id ASC
LIMIT 5;


-- name: q07_top_per_city
WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr

    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY
    city ASC,
    row_num ASC;


-- name: q08_usage_trend
WITH usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb, 1) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_gb,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_average_gb

    FROM monthly_usage
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    previous_month_gb AS usage_sep_gb,

    ROUND(
        100.0 * (data_gb - previous_month_gb)
        / NULLIF(previous_month_gb, 0),
        2
    ) AS usage_change_pct,

    ROUND(moving_average_gb, 2) AS usage_3m_avg_gb

FROM usage_windows
WHERE month = '2026-10'
ORDER BY subscriber_id;


-- name: q09_features
WITH
high_priority AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),

ticket_stats AS (
    SELECT
        t.subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(t.resolution_hours) AS avg_resolution_hours,
        hp.high_priority_tickets
    FROM tickets AS t
    LEFT JOIN high_priority AS hp
        ON hp.subscriber_id = t.subscriber_id
    GROUP BY
        t.subscriber_id,
        hp.high_priority_tickets
),

usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb, 1) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS usage_sep_gb,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb

    FROM monthly_usage
)

SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,

    ts.tickets_90d,
    ROUND(ts.avg_resolution_hours, 2) AS avg_resolution_hours,
    ts.high_priority_tickets,

    ROUND(
        100.0 * (ou.data_gb - ou.usage_sep_gb)
        / NULLIF(ou.usage_sep_gb, 0),
        2
    ) AS usage_change_pct,

    ROUND(ou.usage_3m_avg_gb, 2) AS usage_3m_avg_gb,

    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned

FROM subscribers AS s

INNER JOIN plans AS p
    ON p.plan_id = s.plan_id

LEFT JOIN ticket_stats AS ts
    ON ts.subscriber_id = s.subscriber_id

LEFT JOIN (
    SELECT
        subscriber_id,
        month,
        data_gb,
        usage_sep_gb,
        usage_3m_avg_gb
    FROM usage_windows
    WHERE month = '2026-10'
) AS ou
    ON ou.subscriber_id = s.subscriber_id

ORDER BY s.subscriber_id;