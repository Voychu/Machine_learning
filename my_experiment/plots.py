import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


DIR = "results/exp2"

METHODS = ["PKM", "BKM"]
COLORS = {
 
    "PKM": "blue",
    "BKM": "red",
}

COLORS2 = {

    #"RANDOM": "blue",
    #"KMPP": "red",
    #"NEIGHBORHOOD": "green"
    "ML" : "blue",
    "CL" : "red",
    "BOTH" : "green"
}


DATASETS = ["iris", "breast", "digits", "synth", "imbalanced"]

METRICS = {
    "ari": ("mean_ari", "std_ari", "ARI"),
    "nmi": ("mean_nmi", "std_nmi", "NMI"),
}



def load_results():
    rows = []
    for fname in os.listdir(DIR):
        df = pd.read_csv(os.path.join(DIR, fname))
        rows.append(df)
    return pd.concat(rows, ignore_index=True)



#EKSPERYMENT 1

# df = load_results()

# dataset = "imbalanced"
# partOfData = df[df["dataset"] == dataset]

# for row in partOfData.itertuples(index=False):
#     print(
#         f'{row.method} & '
#         f'{row.mean_nmi:.3f} & {row.std_nmi:.3f} & '
#         f'{row.mean_ari:.3f} & {row.std_ari:.3f} & '
#         f'{row.mean_time:.3f} & {row.std_time:.3f}'
#         f' \\\\\\hline'
#     )


#EKSPERYMENT 2

# percentages = np.linspace(0.01,0.1, 10)

# fig,ax = plt.subplots(1,2,figsize=(14,6),dpi=150)

# df = load_results()



# for method in METHODS:
#     df_m = df[df["method"] == method].sort_values("constraint_pct")

#     x = df_m["constraint_pct"]

#     y = df_m["mean_nmi"]
#     y_std = df_m["std_nmi"]
#     ax[0].plot(x, y, marker="o", label=method, color=COLORS[method])
#     ax[0].plot(x, y + y_std, linestyle='dotted', linewidth=0.7, color=COLORS[method])
#     ax[0].plot(x, y - y_std, linestyle='dotted', linewidth=0.7, color=COLORS[method])

#     y = df_m["mean_ari"]
#     y_std = df_m["std_ari"]
#     ax[1].plot(x, y, marker="o", label=method, color=COLORS[method])
#     ax[1].plot(x, y + y_std, linestyle='dotted', alpha=0.7, color=COLORS[method])
#     ax[1].plot(x, y - y_std, linestyle='dotted', alpha=0.7, color=COLORS[method])

# ax[0].set_title("NMI vs constraint percentage")
# ax[1].set_title("ARI vs constraint percentage")

# for a in ax:
#     a.set_xlabel("Constraint percentage")
#     a.grid(alpha=0.3)
#     a.legend()

# ax[0].set_ylabel("NMI")
# ax[1].set_ylabel("ARI")


fig, ax = plt.subplots(1,1, figsize=(14,6), dpi=150)
df = load_results()

df = df[df["method"]=="BKM"]
df = df.sort_values("constraint_pct")
print(df)


x = df["constraint_pct"]
y = df["mean_time"]
y_std = df["std_time"]

ax.plot(x, y, marker="o", label="BKM", linewidth=0.7, color=COLORS["BKM"])
ax.plot(x, y+y_std, linestyle='dotted', linewidth=0.7, color=COLORS["BKM"])
ax.plot(x, y-y_std, linestyle='dotted', linewidth=0.7, color=COLORS["BKM"])



ax.set_title("BKM - time for constraint_percentages")
ax.set_xlabel("Constraint percentage")
ax.set_ylabel("Time [s]")
ax.legend()

plt.tight_layout()
plt.show()


#EKSPERYMENT 3

# df = load_results()


# for row in df.itertuples(index=False):
#     print(
#         f'{row.weights} & '
#         f'{row.mean_nmi:.3f} & {row.std_nmi:.3f} & '
#         f'{row.mean_ari:.3f} & {row.std_ari:.3f} & '
#         f' \\\\\\hline'
#     )

#EKSPERYMENT 4

# percentages = np.linspace(0.01,0.05, 5)

# fig,ax = plt.subplots(1,2,figsize=(14,6),dpi=150)

# df = load_results()


# INITS = ["RANDOM", "KMPP", "NEIGHBORHOOD"]
# for ini in INITS:
#     df_m = df[df["initialization"] == ini].sort_values("constraint_pct")

#     x = df_m["constraint_pct"]

#     y = df_m["mean_nmi"]
#     y_std = df_m["std_nmi"]
#     ax[0].plot(x, y, marker="o", label=ini, color=COLORS2[ini])
#     ax[0].plot(x, y + y_std, linestyle='dotted', linewidth=0.7, color=COLORS2[ini])
#     ax[0].plot(x, y - y_std, linestyle='dotted', linewidth=0.7, color=COLORS2[ini])

#     y = df_m["mean_ari"]
#     y_std = df_m["std_ari"]
#     ax[1].plot(x, y, marker="o", label=ini, color=COLORS2[ini])
#     ax[1].plot(x, y + y_std, linestyle='dotted', alpha=0.7, color=COLORS2[ini])
#     ax[1].plot(x, y - y_std, linestyle='dotted', alpha=0.7, color=COLORS2[ini])


# ax[0].set_title("NMI vs initialization method")
# ax[1].set_title("ARI vs initialization method")

# for a in ax:
#     a.set_xlabel("Constraint percentage")
#     a.grid(alpha=0.3)
#     a.legend()

# ax[0].set_ylabel("NMI")
# ax[1].set_ylabel("ARI")

# plt.tight_layout()
# plt.show()




###EKSPERYMENT 5

# percentages = np.linspace(0.01,0.05, 5)

# fig,ax = plt.subplots(1,2,figsize=(14,6),dpi=150)

# df = load_results()


# INITS = ["ML", "CL", "BOTH"]
# for ini in INITS:
#     df_m = df[df["constraint"] == ini].sort_values("pct")

#     x = df_m["pct"]

#     y = df_m["mean_nmi"]
#     y_std = df_m["std_nmi"]
#     ax[0].plot(x, y, marker="o", label=ini, color=COLORS2[ini])
#     ax[0].plot(x, y + y_std, linestyle='dotted', linewidth=0.7, color=COLORS2[ini])
#     ax[0].plot(x, y - y_std, linestyle='dotted', linewidth=0.7, color=COLORS2[ini])

#     y = df_m["mean_ari"]
#     y_std = df_m["std_ari"]
#     ax[1].plot(x, y, marker="o", label=ini, color=COLORS2[ini])
#     ax[1].plot(x, y + y_std, linestyle='dotted', alpha=0.7, color=COLORS2[ini])
#     ax[1].plot(x, y - y_std, linestyle='dotted', alpha=0.7, color=COLORS2[ini])


# ax[0].set_title("NMI vs type of constraints")
# ax[1].set_title("ARI vs type of constraints")

# for a in ax:
#     a.set_xlabel("Constraint percentage")
#     a.grid(alpha=0.3)
#     a.legend()

# ax[0].set_ylabel("NMI")
# ax[1].set_ylabel("ARI")

# plt.tight_layout()
# plt.show()
