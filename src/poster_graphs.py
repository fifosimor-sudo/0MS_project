from read_data import data, project_dir
import matplotlib.pyplot as plt
import pandas as pd

poster_graphs_dir = project_dir / "poster_graphs"
poster_graphs_dir.mkdir(exist_ok = True)

# common style for all graphs on the poster
BLUE = "#257de0"
GRAY = "#c4c4c4"
TEXT = "#191919"
TEXT_LIGHT = "#666666"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 13
plt.rcParams["text.color"] = TEXT
plt.rcParams["axes.labelcolor"] = TEXT_LIGHT
plt.rcParams["xtick.color"] = TEXT_LIGHT
plt.rcParams["ytick.color"] = TEXT_LIGHT
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.left"] = False
plt.rcParams["axes.edgecolor"] = GRAY
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

###############################
# SHARE OF SUCCESSFUL PLAYERS #
###############################

successful = (data["target"] == 1).sum()
unsuccessful = (data["target"] == 0).sum()
total = len(data)

names = ["Less than 100 games", "At least 100 games"]
counts = [unsuccessful, successful]
colors = [GRAY, BLUE]

fig, ax = plt.subplots(figsize = (8, 3), layout = "constrained")
bars = ax.barh(names, counts, color = colors, height = 0.6)

# number and percentage next to each bar
for bar, count in zip(bars, counts):
    ax.text(bar.get_width() + total * 0.01, bar.get_y() + bar.get_height() / 2,
            f"{count / total:.0%}  ({count} players)", va = "center", fontsize = 13)

fig.suptitle("Only about 27% of drafted players play at least 100 NHL games",
             fontsize = 16, fontweight = "bold")
ax.set_xlim(0, total * 0.95)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis = "y", length = 0)

fig.savefig(poster_graphs_dir / "target_share.png")
plt.close(fig)

#######################################
# SUCCESSFUL PLAYERS BY OVERALL PICK  #
#######################################

pick_groups = pd.cut(data["overall_pick"], [0, 10, 30, 60, 100, 300],
                     labels = ["1-10", "11-30", "31-60", "61-100", "101+"])
by_pick = data.groupby(pick_groups, observed = True)["target"].agg(["count", "sum", "mean"])
success_rate = by_pick["mean"] * 100

fig, ax = plt.subplots(figsize = (8, 4.5), layout = "constrained")
bars = ax.bar(by_pick.index, success_rate, color = BLUE, width = 0.6)

# success rate and number of successful players of all players in the group above each bar
for bar, rate, successful, players in zip(bars, success_rate, by_pick["sum"], by_pick["count"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
            f"{rate:.0f}%", ha = "center", va = "bottom", fontsize = 14, fontweight = "bold")
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 2,
            f"{successful} of\n{players}", ha = "center", va = "top", fontsize = 10, color = "white")

fig.suptitle("The earlier the pick, the higher the chance to play 100 NHL games",
             fontsize = 16, fontweight = "bold")
ax.set_xlabel("Overall pick in the draft")
ax.set_ylabel("Players with at least 100 games [%]")
ax.set_ylim(0, 100)
ax.tick_params(length = 0)
ax.grid(axis = "y", color = GRAY, linewidth = 0.5, alpha = 0.6)
ax.set_axisbelow(True)

fig.savefig(poster_graphs_dir / "success_by_pick.png")
plt.close(fig)

##################################
# SUCCESSFUL PLAYERS BY POSITION #
##################################

by_position = data.groupby("position")["target"].agg(["count", "sum", "mean"])
by_position = by_position.loc[["F", "D", "G"]]
by_position.index = ["Forwards", "Defensemen", "Goalies"]
success_rate = by_position["mean"] * 100

fig, ax = plt.subplots(figsize = (8, 4.5), layout = "constrained")
bars = ax.bar(by_position.index, success_rate, color = BLUE, width = 0.6)

# success rate and number of successful players of all players in the group above each bar
for bar, rate, successful, players in zip(bars, success_rate, by_position["sum"], by_position["count"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
            f"{rate:.0f}%", ha = "center", va = "bottom", fontsize = 14, fontweight = "bold")
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 2,
            f"{successful} of\n{players}", ha = "center", va = "top", fontsize = 10, color = "white")

fig.suptitle("Goalies have the lowest chance to play 100 NHL games",
             fontsize = 16, fontweight = "bold")
ax.set_xlabel("Position")
ax.set_ylabel("Players with at least 100 games [%]")
ax.set_ylim(0, 100)
ax.tick_params(length = 0)
ax.grid(axis = "y", color = GRAY, linewidth = 0.5, alpha = 0.6)
ax.set_axisbelow(True)

fig.savefig(poster_graphs_dir / "success_by_position.png")
plt.close(fig)

################################
# SUCCESSFUL PLAYERS BY LEAGUE #
################################

# leagues are sorted by success rate, the best league is on the top
# "other" is a mix of many small leagues, so it is on the bottom
by_league = data.groupby("league")["target"].agg(["count", "sum", "mean"])
by_league = by_league.sort_values("mean")
by_league = pd.concat([by_league.loc[["other"]], by_league.drop("other")])
success_rate = by_league["mean"] * 100

fig, ax = plt.subplots(figsize = (8, 9), layout = "constrained")
bars = ax.barh(by_league.index, success_rate, color = BLUE, height = 0.7)

# success rate and number of all players from the league next to each bar
for bar, rate, players in zip(bars, success_rate, by_league["count"]):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{rate:.0f}%  ({players} players)", va = "center", fontsize = 11)

fig.suptitle("Players from USDP/USHL have the highest chance\nto play at least 100 NHL games",
             fontsize = 16, fontweight = "bold")
ax.set_xlabel("Players with at least 100 games [%]")
ax.set_xlim(0, 70)
ax.set_ylim(-0.6, len(by_league) - 0.4)
ax.tick_params(length = 0)
ax.grid(axis = "x", color = GRAY, linewidth = 0.5, alpha = 0.6)
ax.set_axisbelow(True)

fig.savefig(poster_graphs_dir / "success_by_league.png")
plt.close(fig)

#####################
# MODEL COMPARISON  #
#####################

# models are trained in models.py, here we only take the summary table with results
from models import summary

metrics = ["accuracy", "balanced accuracy", "recall", "precision", "F1"]
metric_names = ["Accuracy", "Balanced\naccuracy", "Recall", "Precision", "F1"]

# one color for each model, the model that always predicts 0 is gray
model_colors = {
    "Decision tree" : BLUE,
    "Random forest" : "#f47230",
    "Logistic regression" : "#00b894",
    "Always 0" : GRAY}

fig, ax = plt.subplots(figsize = (10, 5), layout = "constrained")
bar_width = 0.2
positions = range(len(metrics))

for idx, (model, color) in enumerate(model_colors.items()):
    values = summary.loc[summary["model"] == model, metrics].iloc[0] * 100
    x = [position + (idx - 1.5) * bar_width for position in positions]
    bars = ax.bar(x, values, width = bar_width * 0.9, color = color, label = model)

    # value above each bar
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{value:.0f}", ha = "center", va = "bottom", fontsize = 9)

fig.suptitle("Random forest is the best overall, accuracy alone is misleading",
             fontsize = 16, fontweight = "bold")
ax.set_xticks(positions, metric_names)
ax.set_ylabel("Score on test data [%]")
ax.set_ylim(0, 100)
ax.tick_params(length = 0)
ax.grid(axis = "y", color = GRAY, linewidth = 0.5, alpha = 0.6)
ax.set_axisbelow(True)
ax.legend(loc = "upper center", ncols = 4, frameon = False, fontsize = 11, bbox_to_anchor = (0.5, 1.08))

fig.savefig(poster_graphs_dir / "model_comparison.png")
plt.close(fig)

###############################
# COMPUTATION TIMES OF MODELS #
###############################

# only real models, the model that always predicts 0 does not need any computation
models_only = ["Decision tree", "Random forest", "Logistic regression"]
times = summary.set_index("model").loc[models_only[::-1]]
colors = [model_colors[model] for model in times.index]

# two plots next to each other - training time and prediction time
fig, (ax_train, ax_predict) = plt.subplots(1, 2, figsize = (11, 3.5), layout = "constrained", sharey = True)

for ax, column, name, ticks in [(ax_train, "train [ms]", "Training", [10, 100, 1000]),
                                (ax_predict, "predict [ms]", "Prediction", [0.1, 1, 10, 100])]:
    bars = ax.barh(times.index, times[column], color = colors, height = 0.6)

    # time next to each bar
    for bar, value in zip(bars, times[column]):
        ax.text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f} ms", va = "center", fontsize = 12)

    # logarithmic scale, because random forest is about 100 times slower than other models
    ax.set_xscale("log")
    ax.set_xlim(times[column].min() / 3, times[column].max() * 8)
    ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    ax.minorticks_off()
    ax.set_title(name, fontsize = 14, fontweight = "bold")
    ax.set_xlabel("Time [ms], logarithmic scale")
    ax.tick_params(length = 0)
    ax.grid(axis = "x", color = GRAY, linewidth = 0.5, alpha = 0.6)
    ax.set_axisbelow(True)

fig.suptitle("Random forest is by far the slowest model",
             fontsize = 16, fontweight = "bold")

fig.savefig(poster_graphs_dir / "model_times.png")
plt.close(fig)

################################
# CONFUSION MATRICES OF MODELS #
################################

# colors from light (few players) to blue (many players)
from matplotlib.colors import LinearSegmentedColormap
blue_scale = LinearSegmentedColormap.from_list("blue_scale", ["#eaf2fc", BLUE])

results = summary.set_index("model")
largest_cell = results.loc[models_only, ["TN", "FP", "FN", "TP"]].max().max()

fig, axes = plt.subplots(1, 3, figsize = (12, 4.5), layout = "constrained")

for ax, model in zip(axes, models_only):
    tn, fp, fn, tp = results.loc[model, ["TN", "FP", "FN", "TP"]]
    matrix = [[tn, fp], [fn, tp]]
    names = [["TN", "FP"], ["FN", "TP"]]

    ax.imshow(matrix, cmap = blue_scale, vmin = 0, vmax = largest_cell)

    # name and number of players in each cell, white text on dark cells
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            text_color = "white" if value > largest_cell / 2 else TEXT
            ax.text(column, row, f"{names[row][column]}\n{value}", ha = "center", va = "center",
                    fontsize = 14, fontweight = "bold", color = text_color)

    ax.set_title(model, fontsize = 14, fontweight = "bold")
    ax.set_xticks([0, 1], ["< 100", "100+"])
    ax.set_yticks([0, 1], ["< 100", "100+"])
    ax.tick_params(length = 0)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.suptitle("Logistic regression finds the most successful players,\nbut also makes the most false alarms",
             fontsize = 16, fontweight = "bold")

# one label for all three matrices
fig.supxlabel("Predicted NHL games", color = TEXT_LIGHT, fontsize = 13)
fig.supylabel("Real NHL games", color = TEXT_LIGHT, fontsize = 13)

fig.savefig(poster_graphs_dir / "confusion_matrices.png")
plt.close(fig)

######################
# CORRELATION MATRIX #
######################

# draft_size and pick_relative were dropped in read_data.py, so they are calculated again here
correlation_data = data[["year", "overall_pick", "target"]].copy()
correlation_data["draft_size"] = data.groupby("year")["overall_pick"].transform("max")
correlation_data["pick_relative"] = data["overall_pick"] / correlation_data["draft_size"]

columns = ["year", "overall_pick", "draft_size", "pick_relative", "target"]
column_names = ["Year", "Overall pick", "Draft size", "Relative pick", "100+ games"]
correlation = correlation_data[columns].corr()

# negative correlation is orange, no correlation is light gray, positive correlation is blue
red_blue_scale = LinearSegmentedColormap.from_list("red_blue_scale", ["#f47230", "#f2f2f2", BLUE])

fig, ax = plt.subplots(figsize = (7, 6), layout = "constrained")
ax.imshow(correlation, cmap = red_blue_scale, vmin = -1, vmax = 1)

# correlation value in each cell, white text on dark cells
for row in range(len(columns)):
    for column in range(len(columns)):
        # + 0.0 changes -0.00 to 0.00
        value = round(correlation.iloc[row, column], 2) + 0.0
        text_color = "white" if abs(value) > 0.6 else TEXT
        ax.text(column, row, f"{value:.2f}", ha = "center", va = "center",
                fontsize = 13, fontweight = "bold", color = text_color)

fig.suptitle("Overall pick and relative pick are almost the same,\nso only overall pick is used in models",
             fontsize = 16, fontweight = "bold")
ax.set_xticks(range(len(columns)), column_names, rotation = 30, ha = "right")
ax.set_yticks(range(len(columns)), column_names)
ax.tick_params(length = 0)
for spine in ax.spines.values():
    spine.set_visible(False)

fig.savefig(poster_graphs_dir / "correlation_matrix.png")
plt.close(fig)

################################
# DECISION TREE - FIRST LEVELS #
################################

# the real trained tree from models.py
from models import tree, preprocessor, X_train_ready, y_train

nodes = tree.tree_
feature_names = [name.split("__")[1] for name in preprocessor.get_feature_names_out()]
category_names = ["team", "nationality", "position", "league"]

# which training players went through each node of the tree
path = tree.decision_path(X_train_ready)
players_in_node = path.sum(axis = 0).A1
successful_in_node = path.T @ y_train.to_numpy()

# question in the box and answers for the left and right line
def node_question(node):
    feature = feature_names[nodes.feature[node]]
    column = feature.split("_")[0]
    if column in category_names:
        # one-hot column, for example team_Toronto Maple Leafs <= 0.5 means "team is not Toronto"
        value = feature[len(column) + 1:]
        return f"{column.capitalize()} = {value} ?", "no", "yes"
    # threshold is for example 73.5, picks and years are whole numbers so it means pick <= 73
    name = feature.replace("_", " ").capitalize()
    return f"{name} ≤ {int(nodes.threshold[node])} ?", "yes", "no"

# draws the first "levels" levels of the tree into the file
def draw_tree(levels, file_name, figure_size, font_size, title):
    fig, ax = plt.subplots(figsize = figure_size, layout = "constrained")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # node, depth, index in its level -> box is placed to the middle of its part of the width
    to_draw = [(0, 0, 0)]
    while to_draw:
        node, depth, index = to_draw.pop()
        x = (index + 0.5) / 2 ** depth
        y = 0.92 - depth * 0.84 / levels
        players = players_in_node[node]
        rate = successful_in_node[node] / players
        last_level = depth == levels or nodes.children_left[node] == -1

        if last_level:
            prediction = "100+" if nodes.value[node][0].argmax() == 1 else "< 100"
            text = f"{players} players\n{rate:.0%} played 100+\nprediction: {prediction}"
            box_color = BLUE if prediction == "100+" else GRAY
            text_color = "white" if prediction == "100+" else TEXT
        else:
            question, left_answer, right_answer = node_question(node)
            text = f"{question}\n{players} players\n{rate:.0%} played 100+"
            box_color, text_color = "white", TEXT

            # lines to both children with the answer in the middle
            child_y = 0.92 - (depth + 1) * 0.84 / levels
            for child, child_index, answer in [(nodes.children_left[node], index * 2, left_answer),
                                               (nodes.children_right[node], index * 2 + 1, right_answer)]:
                child_x = (child_index + 0.5) / 2 ** (depth + 1)
                ax.plot([x, child_x], [y, child_y], color = GRAY, linewidth = 2, zorder = 1)
                ax.text((x + child_x) / 2, (y + child_y) / 2, answer, ha = "center", va = "center",
                        fontsize = font_size, color = TEXT_LIGHT, backgroundcolor = "white", zorder = 2)
                to_draw.append((child, depth + 1, child_index))

        # questions are white, final boxes are blue (prediction 100+) or gray (prediction < 100)
        ax.text(x, y, text, ha = "center", va = "center", fontsize = font_size, color = text_color, zorder = 3,
                bbox = dict(boxstyle = "round,pad=0.5", facecolor = box_color, edgecolor = GRAY, linewidth = 1.5))

    fig.suptitle(title, fontsize = 16, fontweight = "bold")
    fig.savefig(poster_graphs_dir / file_name)
    plt.close(fig)

draw_tree(2, "decision_tree.png", (12, 6), 12,
          "Decision tree decides mainly by the overall pick (first 2 of 4 levels)")

print(f"\nPoster_graphs were saved to: {poster_graphs_dir}")