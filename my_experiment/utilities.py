import numpy as np
from sklearn.datasets import load_iris, load_digits, load_breast_cancer
import pandas as pd
import random
import numpy as np
import time
import os


from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

from classifiers.bckmeans import BCKMeans
from classifiers.kmeans import KMeans
from classifiers.pckmeans import PCKMeans
from classifiers.copkmeans import COPKMeans

METHODS = {
    "KM": KMeans,
    "CKM": COPKMeans,
    "PKM": PCKMeans,
    "BKM": BCKMeans,
}

def make_normal_blobs(centers, n_samples=1000, weights=None, random_state=None):
    rng = np.random.default_rng(random_state)
    n_classes = len(centers)

    if weights is None:
        weights = [1 / n_classes] * n_classes

    weights = np.array(weights)
    np.isclose(weights.sum(), 1.0)

    class_samples = (weights * n_samples).astype(int)
    assert class_samples.sum() == n_samples


    X_, y_ = [], []
    for l, (c, n) in enumerate(zip(centers, class_samples)):
        std = np.eye(len(c))
        X_.append(rng.multivariate_normal(c, std, size=n))
        y_.append([l] * n)

    shuffle_ind = np.arange(n_samples)
    rng.shuffle(shuffle_ind)
    return np.concatenate(X_)[shuffle_ind], np.concatenate(y_)[shuffle_ind]


def make_beta_blobs(centers, radius=None, a=1, b=1, n_samples=1000, weights=None, random_state=None):
    rng = np.random.default_rng(random_state)
    n_classes = len(centers)
    n_dims = len(centers[0])

    if radius is None:
        radius = np.ones(n_classes)

    if weights is None:
        weights = [1 / n_classes] * n_classes

    weights = np.array(weights)
    # assert weights.sum() == 1

    class_samples = (weights * n_samples).astype(int)
    if class_samples.sum() != n_samples:
        min_class = np.argmin(class_samples)
        class_samples[min_class] += 1

    assert class_samples.sum() == n_samples


    X_, y_ = [], []
    for l, (c, r, n) in enumerate(zip(centers, radius, class_samples)):
        rv = rng.normal(size=(n, n_dims))
        norm = np.linalg.norm(rv, axis=1)
        rv = rv / norm[:, np.newaxis]

        dist = np.sqrt(rng.beta(a, b, size=n)) * r
        rv = rv * dist[:, np.newaxis]

        rv = rv + c

        X_.append(rv)
        y_.append([l] * n)

    shuffle_ind = np.arange(n_samples)
    rng.shuffle(shuffle_ind)
    return np.concatenate(X_)[shuffle_ind], np.concatenate(y_)[shuffle_ind]


def dataset_synthetic_balanced(random_state):
    centers = [[0, 0], [1.5,1.5]]
    return make_normal_blobs(
        centers=centers,
        n_samples=1000,
        weights=[1/2]*2,
        random_state=random_state
    )

def dataset_synthetic_imbalanced(random_state, weights):
    centers = [[0,0], [1.5,1.5]]
    return make_normal_blobs(
        centers=centers,
        n_samples=1000,
        weights=weights,
        random_state=random_state
    )

def dataset_iris():
    data = load_iris()
    return data.data, data.target

def dataset_breast():
    data = load_breast_cancer()
    return data.data, data.target

def dataset_digits():
    data = load_digits()
    return data.data, data.target



def create_constraints(X,y,percentage,seed=1):

   

    n = X.shape[0]
    total_pairs = (n*(n-1)) // 2

    num_of_constraints = int(percentage*total_pairs)

    pairs = []
    for i in range(n):
        for j in range(i+1,n):
            pairs.append((i,j))

    constraint_matrix = np.zeros((n, n), dtype=int)

    random.seed(seed)
    random.shuffle(pairs)

    selected_pairs=pairs[:num_of_constraints]

    for pair in selected_pairs:
        if y[pair[0]]==y[pair[1]]:
            constraint_matrix[pair[0],pair[1]] = 1
        else:
            constraint_matrix[pair[0],pair[1]] = -1


    return constraint_matrix

def create_constraints_with_noise(X,y,percentage_good,percentage_noisy,seed=1):

   

    n = X.shape[0]
    total_pairs = (n*(n-1)) // 2

    num_of_good_constraints = int(percentage_good*total_pairs)
    num_of_bad_constraints = int(percentage_noisy*total_pairs)

    num_of_constraints = num_of_good_constraints+num_of_bad_constraints

    pairs = []
    for i in range(n):
        for j in range(i+1,n):
            pairs.append((i,j))

    constraint_matrix = np.zeros((n, n), dtype=int)

    random.seed(seed)
    random.shuffle(pairs)

    selected_pairs=pairs[:num_of_constraints]

    good_pairs = selected_pairs[:num_of_good_constraints]
    noisy_pairs = selected_pairs[num_of_good_constraints:num_of_constraints]

    for pair in good_pairs:
        if y[pair[0]]==y[pair[1]]:
            constraint_matrix[pair[0],pair[1]] = 1
        else:
            constraint_matrix[pair[0],pair[1]] = -1


    for pair in noisy_pairs:
        if y[pair[0]]==y[pair[1]]:
            constraint_matrix[pair[0],pair[1]] = -1
        else:
            constraint_matrix[pair[0],pair[1]] = 1


    return constraint_matrix

def create_constraints_with_type(X, y, percentage, ctype="Both", seed=1):
    n = X.shape[0]
    total_pairs = (n * (n - 1)) // 2
    num_of_constraints = int(percentage * total_pairs)


    pairs = []
    for i in range(n):
        for j in range(i+1,n):
            pairs.append((i,j))

    constraint_matrix = np.zeros((n, n), dtype=int)

    random.seed(seed)
    random.shuffle(pairs)

    constraint_matrix = np.zeros((n, n), dtype=int)

    count = 0
    idx = 0

    while count < num_of_constraints and idx < len(pairs):
        i, j = pairs[idx]
        idx += 1

        same_label = (y[i] == y[j])

        if ctype == "Both":
            if same_label:
                constraint_matrix[i, j] = 1
            else:
                constraint_matrix[i, j] = -1
            count += 1

        elif ctype == "ML" and same_label:
            constraint_matrix[i, j] = 1
            count += 1

        elif ctype == "CL" and not same_label:
            constraint_matrix[i, j] = -1
            count += 1

    return constraint_matrix



def create_constraint_set(const_mat):
    constraint_set = []
    n = const_mat.shape[0]
    for i in range(n):
        for j in range(i+1,n):

            if const_mat[i,j] == 0:
                continue

            if const_mat[i,j] == 1:
                constraint_set.append((i,j,1,1/n)) # para, ML/CL, prio
            else:
                constraint_set.append((i,j,-1,1/n))
    
    constraint_set = [list(c) for c in constraint_set]
    return constraint_set     


def evaluate_clustering(X,y, method_name, n_clusters, n_iterations, constraint_mat=None, constraint_set=None, random_state=None):

    start = time.perf_counter()
    if method_name == "KM":
        model = KMeans(n_clusters,n_iterations, random_state)
        model.fit(X)
        end = time.perf_counter() - start
    elif method_name == "CKM":
        model = COPKMeans(n_clusters,n_iterations, random_state)
        model.fit(X,constraint_mat)
        end = time.perf_counter() - start
    elif method_name == "PKM":
        model = PCKMeans(n_clusters,n_iterations, random_state=random_state)
        model.fit(X,constraint_mat)
        end = time.perf_counter() - start
    else:
        model = BCKMeans(n_clusters,n_iterations, random_state=random_state)
        model.fit(X,constraint_mat,constraint_set)
        end = time.perf_counter() - start

    y_pred = model.labels
    ari = adjusted_rand_score(y,y_pred)
    nmi = normalized_mutual_info_score(y,y_pred)

    return np.array([end,ari,nmi]) #time, ari, nmi


def first_experiment(methods, datasets, iterations, clutser_iterations, constraint_pct=0.01):

    res = []
    a=1
    for dataset_name in datasets:

        if dataset_name == "iris":
            X,y = dataset_iris()
        elif dataset_name == "breast":
            X,y = dataset_breast()
        elif dataset_name == "digits":
            X,y = dataset_digits()
        elif dataset_name == "synth":
            X,y = dataset_synthetic_balanced(a)
        else: #imbalanced
            X,y = dataset_synthetic_imbalanced(a, weights=[0.2,0.8])

        n_clusters = len(np.unique(y))
        a+=1
        for method_name in methods:
            scores = []
            for i in range(iterations):
                constraint_matrix=None
                constraint_set=None
                if method_name != "KM":
                    constraint_matrix = create_constraints(X,y,constraint_pct,i) #i = seed
                    constraint_set = create_constraint_set(constraint_matrix)

                results = evaluate_clustering(X,y,method_name,n_clusters,clutser_iterations,constraint_mat=constraint_matrix,
                                                        constraint_set=constraint_set,random_state=i)

                
                scores.append(results)
            scores = np.array(scores)
            mean_scores = scores.mean(axis=0)
            std_scores  = scores.std(axis=0)


            row = {
                "method": method_name,
                "dataset": dataset_name,
                "constraint_pct": constraint_pct,
                "mean_time": mean_scores[0], "std_time": std_scores[0],
                "mean_ari": mean_scores[1], "std_ari": std_scores[1],
                "mean_nmi": mean_scores[2], "std_nmi": std_scores[2]
            }
            res.append(row)
            
            df = pd.DataFrame([row])

            file_path = f"results/basics_{method_name}_{dataset_name}.csv"
            header = not os.path.exists(file_path)

            # df.to_csv(file_path, mode='a', index=False, header=header)

            print(f'{method_name} dla {dataset_name} zapisana.')


    return res


def second_experiment(methods,dataset_name,iterations,cluster_iterations):

    constraint_pcts = [0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.1]

    if dataset_name == "iris":
        X,y = dataset_iris()
    elif dataset_name == "breast":
        X,y = dataset_breast()
    elif dataset_name == "digits":
        X,y = dataset_digits()
    elif dataset_name == "synth":
        X,y = dataset_synthetic_balanced(1)
    else: #imbalanced
        X,y = dataset_synthetic_imbalanced(1, weights=[0.2,0.8])

    n_clusters = len(np.unique(y))

    all_results=[]

    for constraint_pct in constraint_pcts:

        res = []

        for method_name in methods:
            
            scores = []

            for i in range(iterations):
                constraint_matrix = create_constraints(X,y,constraint_pct,i) #i = seed
                constraint_set = create_constraint_set(constraint_matrix)

                results = evaluate_clustering(X,y,method_name,n_clusters,cluster_iterations,constraint_mat=constraint_matrix,
                                                        constraint_set=constraint_set,random_state=i)

                
                scores.append(results)
            scores = np.array(scores)
            mean_scores = scores.mean(axis=0)
            std_scores  = scores.std(axis=0)


            res.append((method_name,dataset_name,constraint_pct,mean_scores[0], std_scores[0],mean_scores[1], std_scores[1],mean_scores[2], std_scores[2]))
            print(f'{method_name} dla {constraint_pct} policzona w drugim eksperymencie')

    
        df = pd.DataFrame(res, columns=[
            "method", "dataset", "constraint_pct",
            "mean_time", "std_time",
            "mean_ari", "std_ari",
            "mean_nmi", "std_nmi"
        ])
        df.to_csv(f"results/constraint_pct_{constraint_pct}.csv", index=False)
        all_results.extend(res)
    
    return all_results


def third_experiment(iterations, cluster_iterations, constraint_pct,random_state=1):

    res = []
    weights_list = [
        [0.5, 0.5],
        [0.6, 0.4],
        [0.7, 0.3],
        [0.8, 0.2],
        [0.9, 0.1],
    ]

    for weights in weights_list:
        X, y = dataset_synthetic_imbalanced(random_state=random_state, weights=weights)
        n_clusters = len(np.unique(y))

        scores = []

        for i in range(iterations):
            constraint_matrix = create_constraints(X, y, percentage=constraint_pct, seed=i)
            constraint_set = create_constraint_set(constraint_matrix)

            results = evaluate_clustering(
                X, y,
                method_name="BKM",
                n_clusters=n_clusters,
                n_iterations=cluster_iterations,
                constraint_mat=constraint_matrix,
                constraint_set=constraint_set,
                random_state=i
            )

            scores.append(results)

        scores = np.array(scores)

        mean_time,mean_ari, mean_nmi = scores.mean(axis=0)
        std_time,std_ari, std_nmi   = scores.std(axis=0)

        res.append((
            f"{weights[0]}-{weights[1]}",
            mean_time,std_time,mean_ari, std_ari,mean_nmi,std_nmi))
        print(f'{weights} policzona w trzecim eksperymencie')

    
    
    df = pd.DataFrame(res, columns=[
        "weights",
        "mean_time", "std_time",
        "mean_ari", "std_ari",
        "mean_nmi", "std_nmi"
    ])
    df.to_csv("results/weights.csv", index=False)

    
    return res



def fourth_experiment(iterations, cluster_iterations, random_state=1):

    init_methods = ["KMPP", "RANDOM"]

    X, y = dataset_synthetic_balanced(random_state=random_state)
    n_clusters = len(np.unique(y))

    percentages = [0.01,0.02,0.03,0.04,0.05]

    for pct in percentages:

        res = []
        for init in init_methods:

            scores = []

            for i in range(iterations):

                constraint_matrix = create_constraints(X, y, percentage=pct, seed=i)
                constraint_set = create_constraint_set(constraint_matrix)

                start = time.perf_counter()

                model = BCKMeans(
                    n_clusters=n_clusters,
                    no_of_iterations=cluster_iterations,
                    init_type=init,
                    random_state=i
                )

                model.fit(X, constraint_matrix, constraint_set)

                elapsed = time.perf_counter() - start

                ari = adjusted_rand_score(y, model.labels)
                nmi = normalized_mutual_info_score(y, model.labels)

                scores.append([elapsed, ari, nmi])

            scores = np.array(scores)


            mean_time,mean_ari, mean_nmi = scores.mean(axis=0)
            std_time,std_ari, std_nmi   = scores.std(axis=0)


            res.append((init,pct,mean_time,std_time,mean_ari,std_ari,mean_nmi,std_nmi))
            print(f'{init} dla {pct} policzona w czwartym eksperymencie')

        
        df = pd.DataFrame(res, columns=[
            "initialization", "constraint_pct","mean_time", "std_time",
            "mean_ari", "std_ari",
            "mean_nmi", "std_nmi"
        ])
        df.to_csv(f"results/initializations_{pct}.csv", index=False)


    return res



def fifth_experiment(iterations, cluster_iterations, random_state=1):

    constraint_types = ["CL", "ML"]
    percentages = [0.01,0.02,0.03,0.04,0.05]  
    finalRes = []

    X, y = dataset_synthetic_balanced(random_state=random_state)
    n_clusters = len(np.unique(y))


    for pct in percentages:

        res = []
        for constraint in constraint_types:

            scores = []

            for i in range(iterations):

                constraint_matrix = create_constraints_with_type(X, y, percentage=pct, ctype=constraint, seed=i)
                constraint_set = create_constraint_set(constraint_matrix)

                start = time.perf_counter()

                model = BCKMeans(
                    n_clusters=n_clusters,
                    no_of_iterations=cluster_iterations,
                    random_state=i
                )

                model.fit(X, constraint_matrix, constraint_set)

                elapsed = time.perf_counter() - start

                ari = adjusted_rand_score(y, model.labels)
                nmi = normalized_mutual_info_score(y, model.labels)

                scores.append([elapsed, ari, nmi])

            scores = np.array(scores)


            mean_time,mean_ari, mean_nmi = scores.mean(axis=0)
            std_time,std_ari, std_nmi   = scores.std(axis=0)


            res.append((constraint,pct,mean_time,std_time,mean_ari,std_ari,mean_nmi,std_nmi))
            print(f'{constraint} %{pct} policzona w piątym eksperymencie')

        
        df = pd.DataFrame(res, columns=[
            "constraint", "pct", "mean_time", "std_time",
            "mean_ari", "std_ari",
            "mean_nmi", "std_nmi"
        ])
        df.to_csv(f"results/constraint_type_{pct}.csv", index=False)
        finalRes.extend(res)

    return finalRes

def sixth_experiment(methods, iterations, cluster_iterations, random_state=1):
    X, y = dataset_synthetic_balanced(random_state=random_state)
    n_clusters = len(np.unique(y))
    
    pct_good = 0.027
    pct_noisy = 0.003
    
    res = []

    for method_name in methods:
        scores = []
        for i in range(iterations):
            constraint_matrix = create_constraints_with_noise(
                X, y, 
                percentage_good=0.27, 
                percentage_noisy=0.03, 
                seed=i
            )
            constraint_set = create_constraint_set(constraint_matrix)

            results = evaluate_clustering(
                X, y, method_name, n_clusters, cluster_iterations,
                constraint_mat=constraint_matrix,
                constraint_set=constraint_set,
                random_state=i
            )
            scores.append(results)
        
        scores = np.array(scores)
        mean_s = scores.mean(axis=0)
        std_s = scores.std(axis=0)

        res.append({
            "method": method_name,
            "mean_ari": mean_s[1],
            "std_ari": std_s[1],
            "mean_nmi": mean_s[2],
            "std_nmi": std_s[2],
            "mean_time": mean_s[0]
        })

    df = pd.DataFrame(res)
    df.to_csv("results/noise_comparison.csv", index=False)
    return df



def main():
    import matplotlib.pyplot as plt
    X, y = make_beta_blobs([[2.0, 2.0], [-5, -5]], radius=[2, 2], n_samples=1000, weights=[0.1, 0.9])
    plt.figure(figsize=(10, 10))
    ax = plt.axes()
    ax.scatter(*X.T, c=y, s=10, alpha=0.8)
    plt.tight_layout()
    plt.savefig("foo.png")
    plt.close()

if __name__ == '__main__':
    main()


