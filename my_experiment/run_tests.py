
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utilities import (
    first_experiment,
    second_experiment,
    third_experiment,
    fourth_experiment,
    fifth_experiment,
    sixth_experiment
)

METHODS = ["KM", "CKM", "PKM", "BKM"]
METHODS_N = ["KM", "CKM", "BKM"]
METHODS_SECOND = ["PKM", "BKM"]
METHODS_PKM = ["PKM"]
DATASETS = ["synth", "imbalanced", "iris", "breast", "digits"]

ITERATIONS = 10
CLUSTER_ITERATIONS = 50
random_state = 1

if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)

    res = first_experiment(methods = ["BKM"], datasets=["synth"], iterations=ITERATIONS,clutser_iterations=50,constraint_pct=0.01)
    print(res)


    # print("Pierwszy eksperyment")
    # first_experiment(
    #     methods=METHODS_PKM,
    #     datasets=DATASETS,
    #     iterations=ITERATIONS,
    #     clutser_iterations=CLUSTER_ITERATIONS,
    #     constraint_pct=0.01
    # )
    # print("Pierwszy koniec")

    # print("Drugi eksperyment")
    # second_experiment(
    #     methods=METHODS_PKM,
    #     dataset_name="synth", 
    #     iterations=ITERATIONS,
    #     cluster_iterations=CLUSTER_ITERATIONS
    # )
    # print("Drugi koniec")

    # print("Trzeci eksperyment")
    # third_experiment(
    #     iterations=ITERATIONS,
    #     cluster_iterations=CLUSTER_ITERATIONS,
    #     constraint_pct=0.03,
    #     random_state=random_state
    # )
    # print("Trzeci koniec")

    # print("Czwarty eksperyment")
    # fourth_experiment(
    #     iterations=ITERATIONS,
    #     cluster_iterations=CLUSTER_ITERATIONS,
    #     random_state=random_state
    # )
    # print("Czwarty koniec")

    # print("Piąty eksperyment")
    # fifth_experiment(
    #     iterations=ITERATIONS,
    #     cluster_iterations=CLUSTER_ITERATIONS,
    #     random_state=random_state
    # )
    # print("Piąty koniec")

    # print("Szósty eksperyment")
    # sixth_experiment(
    #     methods=METHODS_SECOND,
    #     iterations=ITERATIONS,
    #     cluster_iterations=CLUSTER_ITERATIONS,
    #     random_state=random_state
    # )
    
