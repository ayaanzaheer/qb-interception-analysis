# build one clean table of pass attempts using SQL (DuckDB)
import duckdb

con = duckdb.connect()

query = """
SELECT
    season,
    week,
    season_type,
    game_id,
    play_id,
    game_date,
    "desc" AS play_desc,    -- text description of the play
    posteam AS team,
    defteam AS opponent,
    passer_player_id AS qb_id,
    passer_player_name AS qb_name,

    -- target: was the pass intercepted
    interception,

    -- throw features
    air_yards,
    pass_length,            -- short or deep
    pass_location,          -- left, middle, right
    qb_hit,
    shotgun,
    no_huddle,

    -- game situation features
    down,
    ydstogo,
    yardline_100,           -- yards from the end zone
    score_differential,
    half_seconds_remaining,
    qtr,
    wp,                     -- win probability before the play

    -- value of the play (for risk vs reward later)
    epa,
    cpoe,
    complete_pass
FROM read_parquet('data/raw/pbp_*.parquet')
WHERE pass_attempt = 1
  AND sack = 0              -- sacks are not throws
  AND qb_spike = 0          -- spikes are not real throws
  AND two_point_attempt = 0
  AND air_yards IS NOT NULL
  AND passer_player_id IS NOT NULL
"""

df = con.execute(query).df()

# save it
df.to_parquet("data/processed/passes.parquet", index=False)

print("rows:", len(df))
print("int rate:", round(df["interception"].mean(), 4))
