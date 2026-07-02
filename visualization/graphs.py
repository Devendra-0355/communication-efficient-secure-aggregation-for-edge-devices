import matplotlib.pyplot as plt


def plot_accuracy(accuracy_history):

    rounds = list(range(1, len(accuracy_history) + 1))

    plt.figure(figsize=(8, 5))

    plt.plot(
        rounds,
        accuracy_history,
        marker='o',
        linewidth=2
    )

    plt.title("Accuracy vs Communication Rounds")

    plt.xlabel("Communication Round")

    plt.ylabel("Accuracy (%)")

    plt.grid(True)

    plt.xticks(rounds)

    plt.savefig("results/accuracy_graph.png")

    plt.show()