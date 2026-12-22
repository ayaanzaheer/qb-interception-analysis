# export one compact table of every throw for the Streamlit dashboard
# run after notebooks/02_model.ipynb (needs data/processed/xint.parquet)
import duckdb

con = duckdb.connect()

con.execute("""
COPY (
    SELECT
        p.qb_id,
        COALESCE(pl.display_name, p.qb_name) AS qb,
        p.team, p.opponent, p.season, p.week, p.game_date,
        p.down, p.ydstogo, p.yardline_100, p.air_yards, p.pass_location,
        p.qb_hit, p.score_differential, p.half_seconds_remaining, p.qtr,
        p.interception, ROUND(x.xint, 5) AS xint, x.low_cost, ROUND(p.epa, 4) AS epa,
        t.was_pressure,
        NULLIF(t.defense_man_zone_type, '') AS man_zone,
        NULLIF(t.defense_coverage_type, '') AS coverage,
        -- FTN charting (2022 and later): did charters mark the throw as interception worthy?
        f.is_interception_worthy AS int_worthy,
        -- keep play text only for interceptions, to keep the file small
        CASE WHEN p.interception = 1 THEN p.play_desc END AS play_desc
    FROM read_parquet('data/processed/passes.parquet') p
    JOIN read_parquet('data/processed/xint.parquet') x USING (game_id, play_id)
    LEFT JOIN read_parquet('data/raw/participation_*.parquet') t
           ON t.nflverse_game_id = p.game_id AND t.play_id = p.play_id
    LEFT JOIN read_parquet('data/raw/ftn_*.parquet') f
           ON f.nflverse_game_id = p.game_id AND CAST(f.nflverse_play_id AS DOUBLE) = CAST(p.play_id AS DOUBLE)
    LEFT JOIN read_parquet('data/raw/players.parquet') pl
           ON pl.gsis_id = p.qb_id
) TO 'results/throws.parquet' (FORMAT parquet, COMPRESSION zstd)
""")

print(con.execute("SELECT COUNT(*), SUM(interception), ROUND(SUM(xint), 1) FROM 'results/throws.parquet'").fetchall())
