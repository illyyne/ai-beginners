import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.neural_network import MLPClassifier, MLPRegressor


def create_nn_model(is_classif, hidden_layers, activation="relu", epochs=10, learning_rate=0.01):
    cls = MLPClassifier if is_classif else MLPRegressor
    return cls(
        hidden_layer_sizes=tuple(hidden_layers),
        activation=activation,
        max_iter=epochs,
        learning_rate_init=learning_rate,
        random_state=100,
    )


def train_nn(model, X, y):
    model.fit(X, y)
    return model


def graph_nn(input_shape, output_shape, num_layers, neurons_per_layer):
    if isinstance(neurons_per_layer, dict):
        layer_sizes = [input_shape] + list(neurons_per_layer.values()) + [output_shape]
    else:
        layer_sizes = [input_shape] + list(neurons_per_layer) + [output_shape]

    left, right, bottom, top = 0.1, 0.9, 0.1, 0.9
    G = nx.Graph()
    v_spacing = (top - bottom) / float(max(layer_sizes))
    h_spacing = (right - left) / float(len(layer_sizes) - 1)

    node_count = 0
    for i, v in enumerate(layer_sizes):
        layer_top = v_spacing * (v - 1) / 2.0 + (top + bottom) / 2.0
        for j in range(v):
            G.add_node(node_count, pos=(left + i * h_spacing, layer_top - j * v_spacing))
            node_count += 1

    for x, (left_nodes, right_nodes) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
        for i in range(left_nodes):
            for j in range(right_nodes):
                G.add_edge(i + sum(layer_sizes[:x]), j + sum(layer_sizes[: x + 1]))

    pos = nx.get_node_attributes(G, "pos")
    fig = plt.figure()
    nx.draw(
        G,
        pos=pos,
        node_color="blue",
        edge_color="black",
        with_labels=False,
        font_size=10,
        node_size=300,
    )
    return fig
