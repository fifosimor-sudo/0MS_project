import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

file_report = open(project_dir / "cleaning_report.txt", "w", encoding = "utf-8")
file_stats = open(project_dir / "data_stats.txt", "w", encoding = "utf-8")

data = pd.read_csv(project_dir / "data" / "nhldraft.csv")
file_report.write(f"Original dataset: {len(data)} rows\n\n")

file_stats.write("DATA BEFORE CLEANING\n")
file_stats.write(f"number of rows: {data.shape[0]}, number of columns: {data.shape[1]}\n\n")

file_stats.write("COLUMN TYPES AND NON-NULL VALUES\n")
data.info(buf = file_stats)
file_stats.write("\n")

file_stats.write("MISSING VALUES IN EACH COLUMN\n")
file_stats.write(data.isna().sum().to_string() + "\n\n")

file_stats.write("DUPLICATED ROWS\n")
file_stats.write(f"{data.duplicated().sum()}\n\n")

file_stats.write("BASIC STATISTICS OF NUMERIC COLUMNS\n")
file_stats.write(data.describe().round(2).to_string() + "\n\n")

# deleting invalid and forfeited picks that are not real picks because they were
# taken from the NHL teams for violation of the league rules
invalid_picks = data["amateur_team"] == "()"
file_report.write(f"Removed invalid or forfeited picks: {invalid_picks.sum()} picks\n")
data = data[~invalid_picks]

missing_position = data["position"].isna()
file_report.write(f"Removed players without position: {missing_position.sum()} players\n")
data = data[~missing_position]

# deleting all the players drafted after year 2014, because they did not have enough time to play
# 100 games in the NHL (covid seasons 2019/20 and 2020/21 were shortened), so it is better to delete
# them and model will learn only trustable data
late_draft_results = data["year"] > 2014
file_report.write(f"Removed players drafted after the year 2014: {late_draft_results.sum()} players\n\n")
data = data[~late_draft_results]

file_report.write(f"Filled missing games_played with 0: {data['games_played'].isna().sum()} players\n")
file_report.write(f"Filled missing goalie_games_played with 0: {data['goalie_games_played'].isna().sum()} players\n\n")
data["games_played"] = data["games_played"].fillna(0)
data["goalie_games_played"] = data["goalie_games_played"].fillna(0)

data["nationality"] = data["nationality"].fillna("unknown")

matches = data[["games_played", "goalie_games_played"]].max(axis = 1)

data["target"] = (matches >= 100).astype(int)

# this function clears the C/LW/RW positions to the F (forward) position
def clear_position(position):
    position = str(position)
    if position.startswith("G"):
        return "G"
    if (position.startswith("D")):
        return "D"
    else:
        return "F"

data["position"] = data["position"].apply(clear_position)

# there are too many teams in dataset, so I justified the teams into just league in which these players played before the draft
data["league"] = data["amateur_team"].str.extract(r"\(([^)]+)\)$")[0].fillna("Unknown")

# fixing typos in league names
data["league"] = data["league"].replace({
    "Finalnd Jr." : "Finland Jr.",
    "HIGH-MA" : "High-MA",
    "Russia 2" : "Russia-2",
    "Germany 2" : "Germany-2"})

# merging historical names of the same league into its current name
data["league"] = data["league"].replace({
    "OHA-Jr." : "OHL",
    "OMJHL" : "OHL",
    "WCHL" : "WHL",
    "Czechoslovakia" : "Czech",
    "Czechoslovakia Jr." : "Czech Jr.",
    "Soviet" : "Russia",
    "Soviet-2" : "Russia-2",
    "Soviet-3" : "Russia-3"})

# merging High schools from different states in US into one category
high_school = data["league"].str.startswith("High-")
file_report.write(f"Merged High schools from different states in the US into one category: {high_school.sum()} players\n")
data.loc[high_school, "league"] = "US High school"

# justifying leagues, from where are not many players drafted, so the poster is cleaner
number_of_players_from_league = data["league"].value_counts()
few_players_from_the_league = number_of_players_from_league[number_of_players_from_league < 50].index
file_report.write(f"Merged leagues with less than 50 players drafted into 'other': {len(few_players_from_the_league)} leagues\n\n")
data.loc[data["league"].isin(few_players_from_the_league), "league"] = "other"

# deleting columns from dataset that are not important
# column AGE because the players before the year 2001 that have not their age by their name, they have not played 100 games in the NHL
# so it would influence the models
data = data.drop(columns = [
    "player", "to_year", "games_played", "goals", "assists", "points",
    "plus_minus", "penalties_minutes", "goalie_games_played", "goalie_wins",
    "goalie_losses", "goalie_ties_overtime", "save_percentage",
    "goals_against_average", "point_shares", "amateur_team", "id",
    "age"])

data = data.drop_duplicates()

# draft size was different over the years so we calculate the relative position of the pick in its draft
data["draft_size"] = data.groupby("year")["overall_pick"].transform("max")
data["pick_relative"] = data["overall_pick"] / data["draft_size"]

file_stats.write("CLEANED DATA\n")
file_stats.write(f"number of rows: {data.shape[0]}, number of columns: {data.shape[1]}\n\n")

file_stats.write("TARGET - PLAYER PLAYED AT LEAST 100 GAMES\n")
target_counts = pd.DataFrame({
    "players" : data["target"].value_counts(),
    "share" : data["target"].value_counts(normalize = True).round(2)})
file_stats.write(target_counts.to_string() + "\n\n")

file_stats.write("CORRELATION MATRIX\n")
file_stats.write(data[["year", "overall_pick", "draft_size", "pick_relative", "target"]].corr().round(2).to_string() + "\n\n")

file_stats.write("SUCCESS RATE BY POSITION\n")
file_stats.write(data.groupby("position")["target"].agg(["count", "mean"]).round(2).to_string() + "\n\n")

file_stats.write("SUCCESS RATE BY OVERALL PICK\n")
pick_groups = pd.cut(data["overall_pick"], [0, 10, 30, 60, 100, 300])
file_stats.write(data.groupby(pick_groups, observed = True)["target"].agg(["count", "mean"]).round(2).to_string() + "\n\n")

file_stats.write("SUCCESS RATE BY THE LEAGUE\n")
file_stats.write(data.groupby("league")["target"].agg(["count", "mean"]).round(2).sort_values("count", ascending = False).to_string() + "\n")

data = data.drop(columns = ["draft_size", "pick_relative"])
file_report.write(f"Final dataset: {len(data)} rows\n")
file_report.close()
file_stats.close()

print("Data were loaded, cleaned and prepared.")
print(f"  - cleaning steps:  {project_dir / 'cleaning_report.txt'}")
print(f"  - data statistics: {project_dir / 'data_stats.txt'}")
print()
