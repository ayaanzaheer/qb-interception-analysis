# download NFL play by play data from nflverse (free, public)
import os
import urllib.request

years = range(2018, 2027)  # 2018 to 2026 seasons
out_dir = "data/raw"
os.makedirs(out_dir, exist_ok=True)

base = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet"

for y in years:
    path = f"{out_dir}/pbp_{y}.parquet"
    if os.path.exists(path):
        print(y, "already downloaded")
        continue
    print("downloading", y)
    urllib.request.urlretrieve(base.format(y), path)

# pressure, time to throw, and coverage (participation data, 2018 to 2025)
part = "https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{}.parquet"
for y in range(2018, 2026):
    path = f"{out_dir}/participation_{y}.parquet"
    if not os.path.exists(path):
        print("downloading participation", y)
        urllib.request.urlretrieve(part.format(y), path)

# player names (for full QB names in the dashboard)
names = f"{out_dir}/players.parquet"
if not os.path.exists(names):
    urllib.request.urlretrieve("https://github.com/nflverse/nflverse-data/releases/download/players/players.parquet", names)

# FTN charting (2022 to 2026): human charters mark throws that should have been intercepted
ftn = "https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/ftn_charting_{}.parquet"
for y in range(2022, 2027):
    path = f"{out_dir}/ftn_{y}.parquet"
    if not os.path.exists(path):
        print("downloading FTN charting", y)
        urllib.request.urlretrieve(ftn.format(y), path)

print("done")
