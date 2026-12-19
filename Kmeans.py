
import numpy as np
import matplotlib.pyplot as plt


def euclidean_distance(point, centroid):
    return np.sqrt(np.sum((point - centroid) ** 2))


def assign_clusters(data, centroids):
    labels = []

    for point in data:
        distances = [
            euclidean_distance(point, center)
            for center in centroids
        ]
        labels.append(np.argmin(distances))

    return np.array(labels)


def update_centroids(data, labels, centroids):
    new_centroids = centroids.copy()

    for i in range(len(centroids)):
        cluster_points = data[labels == i]

        if len(cluster_points) > 0:
            new_centroids[i] = np.mean(
                cluster_points, axis=0
            )

    return new_centroids


def kmeans(data, k=3, max_iterations=100,
           tolerance=0.0001):

    data = np.asarray(data, dtype=float)
    rng = np.random.default_rng(42)

    indices = rng.choice(len(data), k, replace=False)
    centroids = data[indices].copy()

    for iteration in range(max_iterations):

        labels = assign_clusters(data, centroids)

        new_centroids = update_centroids(
            data, labels, centroids
        )

        movement = np.linalg.norm(
            new_centroids - centroids
        )

        centroids = new_centroids

        if movement < tolerance:
            break

    labels = assign_clusters(data, centroids)

    return labels, centroids, iteration + 1


def visualize_clusters(data, labels, centroids):

    plt.figure(figsize=(9, 6))

    for i in range(len(centroids)):
        points = data[labels == i]

        plt.scatter(
            points[:, 0],
            points[:, 1],
            label=f"Cluster {i + 1}"
        )

    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        color="black",
        marker="X",
        s=200,
        label="Centroids"
    )

    plt.title("K-Means Clustering")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


if __name__ == "__main__":

    rng = np.random.default_rng(10)

    cluster1 = rng.normal(
        loc=[2, 2], scale=0.6, size=(50, 2)
    )

    cluster2 = rng.normal(
        loc=[8, 8], scale=0.6, size=(50, 2)
    )

    cluster3 = rng.normal(
        loc=[2, 8], scale=0.6, size=(50, 2)
    )

    data = np.vstack([
        cluster1, cluster2, cluster3
    ])

    labels, centroids, iterations = kmeans(data)

    print("K-Means Clustering Completed")
    print("Total data points:", len(data))
    print("Number of clusters:", len(centroids))
    print("Iterations:", iterations)
    print("Final centroids:")
    print(centroids)

    visualize_clusters(data, labels, centroids)
