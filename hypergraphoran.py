# -*- coding: utf-8 -*-
# Commented out IPython magic to ensure Python compatibility.

#Loading the necessary libraries
import seaborn as sns#visualization
import itertools
import warnings
warnings.filterwarnings("ignore")
import io
import pandas as pd
from math import sqrt
import matplotlib.pyplot as plt
plt.style.use('ggplot')
import matplotlib.dates as mdates
import numpy as np
# %matplotlib inline
import sys
from scipy.stats import randint
from sklearn.model_selection import train_test_split # to split the data into two parts
from sklearn.model_selection import KFold # for cross validation
from sklearn.preprocessing import StandardScaler # for normalization
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline # pipeline making
from sklearn.model_selection import cross_val_score
from sklearn.feature_selection import SelectFromModel
from sklearn import metrics # for the check the error and accuracy of the model
from sklearn.metrics import mean_squared_error,r2_score

import keras
from keras.layers import Dense, LSTM, Dropout
from keras.models import Sequential
from keras.utils import to_categorical  # use this instead of np_utils
from keras.optimizers import SGD
from keras.callbacks import EarlyStopping
import itertools



"""## Hypergraph GCN and TriGNN Hypergraph"""

# Install DGL with CPU support
!pip install dgl

# Install torchdata (required by recent DGL versions)
!pip install torch-data

# Reinstall DGL if necessary
!pip install dgl


threshold = data['wbcqi'].median()
data['label'] = (data['wbcqi'] > threshold).astype(int)

X = data[['rsrq', 'wbcqi']].values
y = data['label'].values

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
num_nodes = X_scaled.shape[0]

# --------------------------
# Build adjacency for S-VGAE
# --------------------------
adj = np.zeros((num_nodes, num_nodes))
for c in [0, 1]:
    idx = np.where(y == c)[0]
    for i in idx:
        adj[i, idx] = 1
np.fill_diagonal(adj, 0)
adj = torch.tensor(adj, dtype=torch.float32)

# Normalize adjacency (D^-0.5 A D^-0.5)
D = torch.diag(adj.sum(dim=1) ** -0.5)
A_norm = D @ adj @ D

# --------------------------
# S-VGAE Encoder
# --------------------------
class Encoder(nn.Module):
    def __init__(self, in_feats, hidden_feats, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_feats, hidden_feats)
        self.fc_mu = nn.Linear(hidden_feats, latent_dim)
        self.fc_logvar = nn.Linear(hidden_feats, latent_dim)

    def forward(self, X, A_norm):
        h = F.relu(A_norm @ self.fc1(X))
        mu = A_norm @ self.fc_mu(h)
        logvar = A_norm @ self.fc_logvar(h)
        return mu, logvar

# --------------------------
# Reparameterization 
    
# --------------------------
def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

# --------------------------
# S-VGAE Decoder
# --------------------------
def decode(Z):
    # Inner product for link prediction
    A_pred = torch.sigmoid(Z @ Z.t())
    return A_pred

# --------------------------
# Model & Optimizer
# --------------------------
in_feats = X_tensor.shape[1]
hidden_feats = 32
latent_dim = 16

encoder = Encoder(in_feats, hidden_feats, latent_dim)
optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)
num_epochs = 20

# Binary cross-entropy loss for adjacency reconstruction
def loss_function(A_pred, A, mu, logvar):
    BCE = F.binary_cross_entropy(A_pred, A)
    # KL divergence
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# --------------------------
# Training
# --------------------------
for epoch in range(num_epochs):
    encoder.train()
    optimizer.zero_grad()
    mu, logvar = encoder(X_tensor, A_norm)
    Z = reparameterize(mu, logvar)
    A_pred = decode(Z)
    loss = loss_function(A_pred, adj, mu, logvar)
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        # Compute accuracy on adjacency reconstruction
        pred = (A_pred > 0.5).float()
        correct = (pred == adj).float().sum()
        acc = correct / (num_nodes * num_nodes) * 100
    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f} | Acc: {acc:.2f}%")

print("Training complete")

# Load Data
# --------------------------


# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)
num_nodes = X_scaled.shape[0]

# --------------------------
# Construct adjacency matrix

np.fill_diagonal(adj, 0)
adj = torch.tensor(adj, dtype=torch.float32)

# --------------------------
# GraphSAGE Layer
# --------------------------
class GraphSAGELayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.linear = nn.Linear(in_feats * 2, out_feats)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, X, adj):
        # Aggregate neighbor features (mean)
        neighbor_agg = torch.matmul(adj, X) / (adj.sum(dim=1, keepdim=True) + 1e-10)
        h = torch.cat([X, neighbor_agg], dim=1)
        return F.relu(self.linear(h))

# --------------------------
# GraphSAGE Model
# --------------------------
class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats):
        super().__init__()
        self.layer1 = GraphSAGELayer(in_feats, hidden_feats)
        self.layer2 = GraphSAGELayer(hidden_feats, hidden_feats)

    def forward(self, X, adj):
        h = self.layer1(X, adj)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, adj)
        return h  # return embeddings for link prediction

# --------------------------
# Link Prediction using Dot Product
# --------------------------
def link_predict(embeddings, edge_idx):
    # edge_idx: list of (i,j) node pairs
    emb_i = embeddings[edge_idx[:, 0]]
    emb_j = embeddings[edge_idx[:, 1]]
    scores = torch.sum(emb_i * emb_j, dim=1)  # dot product
    return torch.sigmoid(scores)

# --------------------------
# Prepare edges for training
# --------------------------
# Positive edges
pos_edges = np.array(np.where(adj.numpy() == 1)).T
num_pos = len(pos_edges)

# Negative edges (equal number)
neg_edges = np.array(np.where(adj.numpy() == 0)).T
neg_edges = neg_edges[np.random.choice(len(neg_edges), num_pos, replace=False)]

edges = np.concatenate([pos_edges, neg_edges], axis=0)
labels = np.concatenate([np.ones(num_pos), np.zeros(num_pos)], axis=0)

# Train/test split
train_idx, test_idx = train_test_split(np.arange(len(edges)), test_size=0.2, random_state=42, stratify=labels)
train_edges = torch.tensor(edges[train_idx], dtype=torch.long)
train_labels = torch.tensor(labels[train_idx], dtype=torch.float32)
test_edges = torch.tensor(edges[test_idx], dtype=torch.long)
test_labels = torch.tensor(labels[test_idx], dtype=torch.float32)

# --------------------------
# Training
# --------------------------
model = GraphSAGE(in_feats=2, hidden_feats=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.BCELoss()
num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    embeddings = model(X_tensor, adj)
    scores = link_predict(embeddings, train_edges)
    loss = criterion(scores, train_labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            test_scores = link_predict(embeddings, test_edges)
            pred = (test_scores > 0.5).float()
            acc = (pred == test_labels).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    embeddings = model(X_tensor, adj)
    test_scores = link_predict(embeddings, test_edges)
    pred = (test_scores > 0.5).float()
    acc = (pred == test_labels).float().mean() * 100

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))


num_nodes = X_scaled.shape[0]

# --------------------------
# Hypergraph construction (class-based)
# --------------------------
# 2 hyperedges: one for class 0, one for class 1
num_hyperedges = 2
H = np.zeros((num_nodes, num_hyperedges))
H[np.where(y==1)[0], 0] = 1  # class 1 hyperedge
H[np.where(y==0)[0], 1] = 1  # class 0 hyperedge

H = torch.tensor(H, dtype=torch.float32)

# Degree matrices
D_v = torch.diag(1.0 / torch.sqrt(H.sum(dim=1) + 1e-10))
D_e = torch.diag(1.0 / (H.sum(dim=0) + 1e-10))

# --------------------------
# Hypergraph convolution layer
# --------------------------
class HyperGraphConv(nn.Module):
    def __init__(self, in_feats, out_feats):
        super(HyperGraphConv, self).__init__()
        self.theta = nn.Parameter(torch.randn(in_feats, out_feats))
        nn.init.xavier_uniform_(self.theta)

    def forward(self, X, H, D_v, D_e):
        HT = H.t()
        X = D_v @ H @ D_e @ HT @ D_v @ X @ self.theta
        return F.relu(X)

# --------------------------
# Hypergraph GCN model
# --------------------------
class HyperGCN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super(HyperGCN, self).__init__()
        self.conv1 = HyperGraphConv(in_feats, hidden_feats)
        self.conv2 = HyperGraphConv(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, H, D_v, D_e):
        h = self.conv1(X, H, D_v, D_e)
        h = F.dropout(h, 0.2)
        h = self.conv2(h, H, D_v, D_e)
        return self.fc(h)

# --------------------------
# Train/test split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training setup
# --------------------------
model = HyperGCN(in_feats=2, hidden_feats=64, num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
num_epochs = 100

# --------------------------
# Training loop
# --------------------------
for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H, D_v, D_e)
    loss = criterion(logits[train_mask], y_tensor[train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Test Acc: {acc:.4f}")

# --------------------------
# Predictions
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, H, D_v, D_e)
    preds = torch.argmax(logits, dim=1).numpy()

print("First 20 predictions:", preds[:20])

model.eval()
with torch.no_grad():
    logits = model(X_tensor, H, D_v, D_e)
    preds = torch.argmax(logits, dim=1).numpy()

print("First 20 predictions:", preds[:100])

"""## Regularized version"""

# --------------------------
# Hypergraph construction (class-based)
# --------------------------
num_hyperedges = 2
H = np.zeros((num_nodes, num_hyperedges))
H[np.where(y==1)[0], 0] = 1  # class 1 hyperedge
H[np.where(y==0)[0], 1] = 1  # class 0 hyperedge
H = torch.tensor(H, dtype=torch.float32)

# Degree matrices
D_v = torch.diag(1.0 / torch.sqrt(H.sum(dim=1) + 1e-10))
D_e = torch.diag(1.0 / (H.sum(dim=0) + 1e-10))

# --------------------------
# Hypergraph convolution layer
# --------------------------
class HyperGraphConv(nn.Module):
    def __init__(self, in_feats, out_feats):
        super(HyperGraphConv, self).__init__()
        self.theta = nn.Parameter(torch.randn(in_feats, out_feats))
        nn.init.xavier_uniform_(self.theta)
        self.bn = nn.BatchNorm1d(out_feats)  # BatchNorm for stability

    def forward(self, X, H, D_v, D_e):
        HT = H.t()
        X = D_v @ H @ D_e @ HT @ D_v @ X @ self.theta
        X = self.bn(X)
        return F.relu(X)

# --------------------------
# Hypergraph GCN model with regularization
# --------------------------
class HyperGCN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes, dropout=0.3):
        super(HyperGCN, self).__init__()
        self.conv1 = HyperGraphConv(in_feats, hidden_feats)
        self.conv2 = HyperGraphConv(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)
        self.dropout = dropout

    def forward(self, X, H, D_v, D_e):
        h = self.conv1(X, H, D_v, D_e)
        h = F.dropout(h, self.dropout, training=self.training)
        h = self.conv2(h, H, D_v, D_e)
        h = F.dropout(h, self.dropout, training=self.training)
        return self.fc(h)

# --------------------------
# Train/test split
# --------------------------
train_idx, test_idx = train_test_split(
    np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y
)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training setup with L2 regularization
# --------------------------
model = HyperGCN(in_feats=2, hidden_feats=64, num_classes=2, dropout=0.3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)  # L2 weight decay
num_epochs = 100

# --------------------------
# Training loop
# --------------------------
for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H, D_v, D_e)
    loss = criterion(logits[train_mask], y_tensor[train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Test Acc: {acc:.4f}")

# --------------------------
# Predictions
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, H, D_v, D_e)
    preds = torch.argmax(logits, dim=1).numpy()

"""Tri-subgraph sketching (Algorithm 1)

Tri-subgraph labeling (Algorithm 3)

Edge/Hyperedge attribute generation (Algorithm 4)

Hypergraph convolution with attention (Algorithm 5)

Link prediction

Constructs a hypergraph using class-based hyperedges.

Implements Tri-subgraph sketching to extract a local neighborhood around target nodes.

Applies Tri-subgraph labeling for each node.

Generates edge/hyperedge attributes to feed into hypergraph convolution.

Uses hypergraph convolution with attention to aggregate high-order interactions.

Performs link prediction (binary classification) for traffic steering
"""

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)
num_nodes = X_scaled.shape[0]

# --------------------------
# Class-based hypergraph construction

H = np.zeros((num_nodes, num_hyperedges))
H[np.where(y==1)[0], 0] = 1  # class 1 hyperedge
H[np.where(y==0)[0], 1] = 1  # class 0 hyperedge
H = torch.tensor(H, dtype=torch.float32)

# Degree matrices
D_v = torch.diag(1.0 / torch.sqrt(H.sum(dim=1) + 1e-10))
D_e = torch.diag(1.0 / (H.sum(dim=0) + 1e-10))

# --------------------------
# Tri-subgraph sketching (Algorithm 1)
# --------------------------
def tri_subgraph_sketch(H, target_nodes):
    """
    Extracts a 1-hop neighborhood around target nodes using triangles.
    H: hypergraph incidence matrix (num_nodes x num_hyperedges)
    target_nodes: tuple (v1, v2)
    """
    v1, v2 = target_nodes
    neighbors_v1 = H[v1].nonzero(as_tuple=True)[0]
    neighbors_v2 = H[v2].nonzero(as_tuple=True)[0]

    # Nodes that share at least one hyperedge with v1 or v2
    tri_nodes = torch.unique(torch.cat([neighbors_v1, neighbors_v2, torch.tensor([v1,v2])]))
    return tri_nodes

# --------------------------
# Tri-subgraph labeling (Algorithm 3)
# --------------------------
def tri_subgraph_labeling(sub_nodes, target_nodes):
    """
    Assign labels to nodes in subgraph based on distance from target nodes
    """
    v1, v2 = target_nodes
    labels = torch.zeros(len(sub_nodes), dtype=torch.long)
    node_idx_map = {n.item(): i for i, n in enumerate(sub_nodes)}

    for node in sub_nodes:
        n = node.item()
        if n == v1 or n == v2:
            labels[node_idx_map[n]] = 1
        else:
            # Simple distance-based labeling using 1-hop neighbors
            labels[node_idx_map[n]] = 1 + ((n-v1)**2 + (n-v2)**2)//2
    return labels

# --------------------------
# Edge/hyperedge attribute generation (Algorithm 4)
# --------------------------
def generate_edge_attributes(sub_nodes, X_tensor, labels):
    """
    Generates edge attributes by combining node features and labels
    """
    node_feats = X_tensor[sub_nodes]
    num_sub = len(sub_nodes)
    edge_attrs = []
    for i in range(num_sub):
        for j in range(i+1, num_sub):
            feat = torch.cat([node_feats[i], node_feats[j], labels[i].unsqueeze(0), labels[j].unsqueeze(0)])
            edge_attrs.append(feat)
    return torch.stack(edge_attrs)

# --------------------------
# Hypergraph convolution with attention (Algorithm 5)
# --------------------------
class HyperConvAttention(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.W = nn.Parameter(torch.randn(in_feats, out_feats))
        nn.init.xavier_uniform_(self.W)
        self.att = nn.Linear(2*out_feats, 1)

    def forward(self, X, H, D_v, D_e):
        # Hypergraph convolution
        X_conv = D_v @ H @ D_e @ H.t() @ D_v @ X @ self.W

        # Attention over nodes in same hyperedge
        nodes, edges = H.nonzero(as_tuple=True)
        x_src = X_conv[nodes]
        x_dst = X_conv[nodes]
        a_input = torch.cat([x_src, x_dst], dim=1)
        alpha = torch.sigmoid(self.att(a_input)).squeeze()

        agg = torch.zeros_like(X_conv)
        agg.index_add_(0, nodes, alpha.unsqueeze(1) * x_dst)
        return F.relu(X_conv + agg)

# --------------------------
# Full Hypergraph GNN model
# --------------------------
class HyperGNN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.conv1 = HyperConvAttention(in_feats, hidden_feats)
        self.conv2 = HyperConvAttention(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, H, D_v, D_e):
        h = self.conv1(X, H, D_v, D_e)
        h = F.dropout(h, 0.2)
        h = self.conv2(h, H, D_v, D_e)
        return self.fc(h)

# --------------------------
# Train/test split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training
# --------------------------
model = HyperGNN(in_feats=2, hidden_feats=64, num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H, D_v, D_e)
    loss = criterion(logits[train_mask], y_tensor[train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Test Acc: {acc:.4f}")

# --------------------------
# Link prediction for a target pair (example)
# --------------------------
def predict_link(u_i, r_j):
    # Tri-subgraph
    sub_nodes = tri_subgraph_sketch(H, (u_i, r_j))
    labels = tri_subgraph_labeling(sub_nodes, (u_i, r_j))
    edge_attrs = generate_edge_attributes(sub_nodes, X_tensor, labels)

    # Predict link using model
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor, H, D_v, D_e)
        pred = torch.argmax(logits[u_i], dim=0)
    return pred.item()

# Example link prediction
print("Predicted link for nodes 0,1:", predict_link(0,1))


H = np.zeros((num_nodes, num_hyperedges))
H[np.where(y==1)[0], 0] = 1  # Hyperedge for class 1
H[np.where(y==0)[0], 1] = 1  # Hyperedge for class 0
H = torch.tensor(H, dtype=torch.float32)

# Compute degree matrices for hypergraph convolution
D_v = torch.diag(1.0 / torch.sqrt(H.sum(dim=1) + 1e-10))
D_e = torch.diag(1.0 / (H.sum(dim=0) + 1e-10))

# --------------------------
# Step 2: Tri-subgraph Sketching (Algorithm 1)
# Extracts 1-hop neighborhood around target nodes (v1,v2)
# --------------------------
def tri_subgraph_sketch(H, target_nodes):
    v1, v2 = target_nodes
    # Hyperedges connected to target nodes
    h_v1 = H[v1].nonzero(as_tuple=True)[0]
    h_v2 = H[v2].nonzero(as_tuple=True)[0]
    # Nodes connected to these hyperedges
    nodes_v1 = (H[:, h_v1].sum(dim=1) > 0).nonzero(as_tuple=True)[0]
    nodes_v2 = (H[:, h_v2].sum(dim=1) > 0).nonzero(as_tuple=True)[0]
    # Union with target nodes
    tri_nodes = torch.unique(torch.cat([nodes_v1, nodes_v2, torch.tensor([v1, v2])]))
    return tri_nodes

# --------------------------
# Step 3: Tri-subgraph Labeling (Algorithm 3)
# Assigns labels based on structural importance w.r.t. target nodes
# --------------------------
def tri_subgraph_labeling(sub_nodes, target_nodes):
    v1, v2 = target_nodes
    labels = torch.zeros(len(sub_nodes), dtype=torch.long)
    node_map = {n.item(): i for i, n in enumerate(sub_nodes)}
    for n in sub_nodes:
        node_idx = node_map[n.item()]
        if n.item() == v1 or n.item() == v2:
            labels[node_idx] = 1
        else:
            # Distance-based labeling (simple approximation for demo)
            labels[node_idx] = 1 + ((n - v1)**2 + (n - v2)**2)//2
    return labels

# --------------------------
# Step 4: Edge/Hyperedge Attribute Generation (Algorithm 4)
# --------------------------
def generate_edge_attributes(sub_nodes, X_tensor, labels):
    node_feats = X_tensor[sub_nodes]
    num_sub = len(sub_nodes)
    edge_attrs = []
    for i in range(num_sub):
        for j in range(i+1, num_sub):
            feat = torch.cat([node_feats[i], node_feats[j], labels[i].unsqueeze(0), labels[j].unsqueeze(0)])
            edge_attrs.append(feat)
    return torch.stack(edge_attrs)

# --------------------------
# Step 5: Hypergraph Convolution with Attention (Algorithm 5)
# --------------------------
class HyperConvAttention(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.W = nn.Parameter(torch.randn(in_feats, out_feats))
        nn.init.xavier_uniform_(self.W)
        self.att = nn.Linear(2*out_feats, 1)  # Attention mechanism

    def forward(self, X, H, D_v, D_e):
        # Hypergraph convolution
        X_conv = D_v @ H @ D_e @ H.t() @ D_v @ X @ self.W

        # Attention aggregation across nodes in same hyperedge
        nodes, hyperedges = H.nonzero(as_tuple=True)
        x_src = X_conv[nodes]
        x_dst = X_conv[nodes]  # Using same nodes for simplicity
        a_input = torch.cat([x_src, x_dst], dim=1)
        alpha = torch.sigmoid(self.att(a_input)).squeeze()
        agg = torch.zeros_like(X_conv)
        agg.index_add_(0, nodes, alpha.unsqueeze(1) * x_dst)
        return F.relu(X_conv + agg)

# --------------------------
# Full Hypergraph GNN
# --------------------------
class HyperGNN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.conv1 = HyperConvAttention(in_feats, hidden_feats)
        self.conv2 = HyperConvAttention(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, H, D_v, D_e):
        h = self.conv1(X, H, D_v, D_e)
        h = F.dropout(h, 0.2)
        h = self.conv2(h, H, D_v, D_e)
        return self.fc(h)

# --------------------------
# Train/Test split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training
# --------------------------
model = HyperGNN(in_feats=2, hidden_feats=64, num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H, D_v, D_e)
    loss = criterion(logits[train_mask], y_tensor[train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Test Acc: {acc:.4f}")

# --------------------------
# Step 6: Link Prediction (Algorithm 2 / final step)
# --------------------------
def predict_link(u_i, r_j):
    # 1. Tri-subgraph sketching
    sub_nodes = tri_subgraph_sketch(H, (u_i, r_j))
    # 2. Tri-subgraph labeling
    labels = tri_subgraph_labeling(sub_nodes, (u_i, r_j))
    # 3. Edge attributes
    edge_attrs = generate_edge_attributes(sub_nodes, X_tensor, labels)
    # 4. Hypergraph convolution + attention
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor, H, D_v, D_e)
        pred = torch.argmax(logits[u_i], dim=0)
    return pred.item()

# Example prediction
print("Predicted link for nodes 0,1:", predict_link(0,1))

"""## HyperSAGE"""

## HyperSAGE


# --------------------------
# Step 2: Hypergraph Construction (class-based)
# --------------------------
num_hyperedges = 2
H = np.zeros((num_nodes, num_hyperedges))
H[np.where(y == 1)[0], 0] = 1
H[np.where(y == 0)[0], 1] = 1
H = torch.tensor(H, dtype=torch.float32)

# Degree normalization
D_v_inv = torch.diag(1.0 / (H.sum(dim=1) + 1e-10))
D_e_inv = torch.diag(1.0 / (H.sum(dim=0) + 1e-10))

# --------------------------
# Step 3: HyperSAGE (p = 1) Layer
# --------------------------
class HyperSAGE_Layer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.node_fc = nn.Linear(in_feats, out_feats)
        self.edge_fc = nn.Linear(in_feats, out_feats)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.node_fc.weight)
        nn.init.xavier_uniform_(self.edge_fc.weight)

    def forward(self, X, H):
        # Node -> Hyperedge aggregation
        edge_emb = torch.matmul(H.t(), X)  # Sum over nodes
        edge_deg = H.sum(dim=0, keepdim=True) + 1e-10
        edge_emb = edge_emb / edge_deg.t()  # Mean over incident nodes

        # Hyperedge -> Node aggregation
        node_emb = torch.matmul(H, edge_emb)
        node_deg = H.sum(dim=1, keepdim=True) + 1e-10
        node_emb = node_emb / node_deg  # Mean over connected hyperedges

        # Linear transformations + combine
        node_msg = self.node_fc(X)
        edge_msg = self.edge_fc(node_emb)
        return F.relu(node_msg + edge_msg)

# --------------------------
# Step 4: Full HyperSAGE Model (2 layers)
# --------------------------
class HyperSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.layer1 = HyperSAGE_Layer(in_feats, hidden_feats)
        self.layer2 = HyperSAGE_Layer(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, H):
        h = self.layer1(X, H)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, H)
        return self.fc(h)

# --------------------------
# Step 5: Train/Test Split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Step 6: Training
# --------------------------
model = HyperSAGE(in_feats=2, hidden_feats=64, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H)
    loss = criterion(logits[train_mask], y_tensor[train_mask])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Step 7: Final Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, H)
    preds = torch.argmax(logits[test_mask], dim=1)
    acc = (preds == y_tensor[test_mask]).float().mean() * 100

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))

"""## HyperSAGE with less edges"""


# --------------------------
# Construct k-NN Hypergraph
# --------------------------
k = 5  # nodes per hyperedge
H = np.zeros((num_nodes, num_nodes))  # each node as a hyperedge
nbrs = NearestNeighbors(n_neighbors=k+1).fit(X_scaled)
distances, indices = nbrs.kneighbors(X_scaled)

for i in range(num_nodes):
    for j in indices[i][1:]:  # skip self
        H[j, i] = 1

H = torch.tensor(H, dtype=torch.float32)

# --------------------------
# HyperSAGE Layer (p = 1)
# --------------------------
class HyperSAGE_Layer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.node_fc = nn.Linear(in_feats, out_feats)
        self.edge_fc = nn.Linear(in_feats, out_feats)
        nn.init.xavier_uniform_(self.node_fc.weight)
        nn.init.xavier_uniform_(self.edge_fc.weight)

    def forward(self, X, H):
        # Node -> Hyperedge
        edge_emb = torch.matmul(H.t(), X)
        edge_deg = H.sum(dim=0, keepdim=True) + 1e-10
        edge_emb = edge_emb / edge_deg.t()

        # Hyperedge -> Node
        node_emb = torch.matmul(H, edge_emb)
        node_deg = H.sum(dim=1, keepdim=True) + 1e-10
        node_emb = node_emb / node_deg

        return F.relu(self.node_fc(X) + self.edge_fc(node_emb))

# --------------------------
# HyperSAGE Model (2 layers)
# --------------------------
class HyperSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.layer1 = HyperSAGE_Layer(in_feats, hidden_feats)
        self.layer2 = HyperSAGE_Layer(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, H):
        h = self.layer1(X, H)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, H)
        return self.fc(h)

# --------------------------
# Train/Test Split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training
# --------------------------
model = HyperSAGE(in_feats=2, hidden_feats=64, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

num_epochs = 20  # shorter for testing
for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H)
    loss = criterion(logits[train_mask], y_tensor[train_mask])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, H)
    preds = torch.argmax(logits[test_mask], dim=1)
    acc = (preds == y_tensor[test_mask]).float().mean() * 100

print("\nFinal Test Accuracy: {:.2f}%".format(acc.item()))

# --------------------------
# Step 6: Training (continued)
# --------------------------
model = HyperSAGE(in_feats=2, hidden_feats=64, num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, H)
    loss = criterion(logits[train_mask], y_tensor[train_mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Test Acc: {acc:.4f}")

# --------------------------
# Step 7: Predictions
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, H)
    preds = torch.argmax(logits, dim=1).numpy()


# --------------------------
# Construct heterogeneous adjacency matrices
 # UE->RU connections
adj_RU_UE = adj_UE_RU.T  # RU->UE

adj_UE_RU = torch.tensor(adj_UE_RU, dtype=torch.float32)
adj_RU_UE = torch.tensor(adj_RU_UE, dtype=torch.float32)

# --------------------------
# HetGCN Layer
# --------------------------
class HetGCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.W_UE = nn.Linear(in_feats, out_feats)
        self.W_RU = nn.Linear(in_feats, out_feats)
        nn.init.xavier_uniform_(self.W_UE.weight)
        nn.init.xavier_uniform_(self.W_RU.weight)

    def forward(self, X, adj_UE_RU, adj_RU_UE):
        # UE -> RU aggregation
        h_RU = torch.matmul(adj_UE_RU.T, X) / (adj_UE_RU.sum(dim=0, keepdim=True).T + 1e-10)
        h_RU = self.W_RU(h_RU)

        # RU -> UE aggregation
        h_UE = torch.matmul(adj_RU_UE.T, X) / (adj_RU_UE.sum(dim=0, keepdim=True).T + 1e-10)
        h_UE = self.W_UE(h_UE)

        # Combine
        return F.relu(h_UE + h_RU)

# --------------------------
# HetGCN Model (2 layers)
# --------------------------
class HetGCN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.layer1 = HetGCNLayer(in_feats, hidden_feats)
        self.layer2 = HetGCNLayer(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, adj_UE_RU, adj_RU_UE):
        h = self.layer1(X, adj_UE_RU, adj_RU_UE)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, adj_UE_RU, adj_RU_UE)
        return self.fc(h)

# --------------------------
# Train/Test Split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training
# --------------------------
model = HetGCN(in_feats=2, hidden_feats=64, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

num_epochs = 20  # short for testing
for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, adj_UE_RU, adj_RU_UE)
    loss = criterion(logits[train_mask], y_tensor[train_mask])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, adj_UE_RU, adj_RU_UE)
    preds = torch.argmax(logits[test_mask], dim=1)
    acc = (preds == y_tensor[test_mask]).float().mean() * 100

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))

# --------------------------
# Construct adjacency matrix 


np.fill_diagonal(adj, 0)  # no self-loops
adj = torch.tensor(adj, dtype=torch.float32)

# --------------------------
# GraphSAGE Layer
# --------------------------
class GraphSAGELayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.linear = nn.Linear(in_feats*2, out_feats)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, X, adj):
        # Neighbor aggregation (mean)
        neighbor_agg = torch.matmul(adj, X) / (adj.sum(dim=1, keepdim=True) + 1e-10)
        h = torch.cat([X, neighbor_agg], dim=1)  # concat node and neighbor features
        return F.relu(self.linear(h))

# --------------------------
# Full GraphSAGE Model (2 layers)
# --------------------------
class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.layer1 = GraphSAGELayer(in_feats, hidden_feats)
        self.layer2 = GraphSAGELayer(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, adj):
        h = self.layer1(X, adj)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, adj)
        return self.fc(h)

# --------------------------
# Train/Test Split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training
# --------------------------
model = GraphSAGE(in_feats=2, hidden_feats=64, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

num_epochs = 20  # short for testing
for epoch in range(num_epochs):
    model.train()
    logits = model(X_tensor, adj)
    loss = criterion(logits[train_mask], y_tensor[train_mask])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(logits[test_mask], dim=1)
            acc = (pred == y_tensor[test_mask]).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    logits = model(X_tensor, adj)
    preds = torch.argmax(logits[test_mask], dim=1)
    acc = (preds == y_tensor[test_mask]).float().mean() * 100

print("\nFinal Test Accuracy: {:.2f}%".format(acc.item()))
# --------------------------

# --------------------------
# GraphSAGE Layer
# --------------------------
class GraphSAGELayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.linear = nn.Linear(in_feats * 2, out_feats)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, X, adj):
        # Aggregate neighbor features (mean)
        neighbor_agg = torch.matmul(adj, X) / (adj.sum(dim=1, keepdim=True) + 1e-10)
        h = torch.cat([X, neighbor_agg], dim=1)
        return F.relu(self.linear(h))

# --------------------------
# GraphSAGE Model
# --------------------------
class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats):
        super().__init__()
        self.layer1 = GraphSAGELayer(in_feats, hidden_feats)
        self.layer2 = GraphSAGELayer(hidden_feats, hidden_feats)

    def forward(self, X, adj):
        h = self.layer1(X, adj)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, adj)
        return h  # return embeddings for link prediction

# --------------------------
# Link Prediction using Dot Product
# --------------------------
def link_predict(embeddings, edge_idx):
    # edge_idx: list of (i,j) node pairs
    emb_i = embeddings[edge_idx[:, 0]]
    emb_j = embeddings[edge_idx[:, 1]]
    scores = torch.sum(emb_i * emb_j, dim=1)  # dot product
    return torch.sigmoid(scores)

# --------------------------
# edges for training
# --------------------------
# Positive edges
pos_edges = np.array(np.where(adj.numpy() == 1)).T
num_pos = len(pos_edges)

# Negative edges (qual number)
neg_edges = np.array(np.where(adj.numpy() == 0)).T
neg_edges = neg_edges[np.random.choice(len(neg_edges), num_pos, replace=False)]

edges = np.concatenate([pos_edges, neg_edges], axis=0)
labels = np.concatenate([np.ones(num_pos), np.zeros(num_pos)], axis=0)

# Train/test split
train_idx, test_idx = train_test_split(np.arange(len(edges)), test_size=0.2, random_state=42, stratify=labels)
train_edges = torch.tensor(edges[train_idx], dtype=torch.long)
train_labels = torch.tensor(labels[train_idx], dtype=torch.float32)
test_edges = torch.tensor(edges[test_idx], dtype=torch.long)
test_labels = torch.tensor(labels[test_idx], dtype=torch.float32)

# --------------------------
# Training
# --------------------------
model = GraphSAGE(in_feats=2, hidden_feats=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.BCELoss()
num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    embeddings = model(X_tensor, adj)
    scores = link_predict(embeddings, train_edges)
    loss = criterion(scores, train_labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            test_scores = link_predict(embeddings, test_edges)
            pred = (test_scores > 0.5).float()
            acc = (pred == test_labels).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    embeddings = model(X_tensor, adj)
    test_scores = link_predict(embeddings, test_edges)
    pred = (test_scores > 0.5).float()
    acc = (pred == test_labels).float().mean() * 100

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))


num_nodes = X_scaled.shape[0]


# Symmetrically normalize adjacency
I = torch.eye(num_nodes)
A_hat = adj + I
D_hat = torch.diag(torch.sum(A_hat, dim=1))
D_hat_inv_sqrt = torch.linalg.inv(torch.sqrt(D_hat))
A_norm = torch.matmul(torch.matmul(D_hat_inv_sqrt, A_hat), D_hat_inv_sqrt)

# --------------------------
# GCN Layer
# --------------------------
class GCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.linear = nn.Linear(in_feats, out_feats)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, X, A_norm):
        h = torch.matmul(A_norm, X)
        h = self.linear(h)
        return F.relu(h)

# --------------------------
# GCN Model
# --------------------------
class GCN(nn.Module):
    def __init__(self, in_feats, hidden_feats):
        super().__init__()
        self.layer1 = GCNLayer(in_feats, hidden_feats)
        self.layer2 = GCNLayer(hidden_feats, hidden_feats)

    def forward(self, X, A_norm):
        h = self.layer1(X, A_norm)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, A_norm)
        return h  # embeddings for link prediction

# --------------------------
# Link Prediction via Dot Product
# --------------------------
def link_predict(embeddings, edge_idx):
    emb_i = embeddings[edge_idx[:, 0]]
    emb_j = embeddings[edge_idx[:, 1]]
    scores = torch.sum(emb_i * emb_j, dim=1)
    return torch.sigmoid(scores)

# --------------------------
# Prepare edges for training
# --------------------------
pos_edges = np.array(np.where(adj.numpy() == 1)).T
num_pos = len(pos_edges)

neg_edges = np.array(np.where(adj.numpy() == 0)).T
neg_edges = neg_edges[np.random.choice(len(neg_edges), num_pos, replace=False)]

edges = np.concatenate([pos_edges, neg_edges], axis=0)
labels = np.concatenate([np.ones(num_pos), np.zeros(num_pos)], axis=0)

train_idx, test_idx = train_test_split(np.arange(len(edges)), test_size=0.2, random_state=42, stratify=labels)
train_edges = torch.tensor(edges[train_idx], dtype=torch.long)
train_labels = torch.tensor(labels[train_idx], dtype=torch.float32)
test_edges = torch.tensor(edges[test_idx], dtype=torch.long)
test_labels = torch.tensor(labels[test_idx], dtype=torch.float32)

# --------------------------
# Training
# --------------------------
model = GCN(in_feats=2, hidden_feats=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.BCELoss()
num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    embeddings = model(X_tensor, A_norm)
    scores = link_predict(embeddings, train_edges)
    loss = criterion(scores, train_labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            test_scores = link_predict(embeddings, test_edges)
            pred = (test_scores > 0.5).float()
            acc = (pred == test_labels).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Test Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    embeddings = model(X_tensor, A_norm)
    test_scores = link_predict(embeddings, test_edges)
    pred = (test_scores > 0.5).float()
    acc = (pred == test_labels).float().mean() * 100

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))

num_nodes = X_scaled.shape[0]


np.fill_diagonal(adj, 0)
adj = torch.tensor(adj, dtype=torch.float32)

# Symmetrically normalize adjacency
I = torch.eye(num_nodes)
A_hat = adj + I
D_hat = torch.diag(torch.sum(A_hat, dim=1))
D_hat_inv_sqrt = torch.linalg.inv(torch.sqrt(D_hat))
A_norm = torch.matmul(torch.matmul(D_hat_inv_sqrt, A_hat), D_hat_inv_sqrt)

# --------------------------
# KernelGCN Layer
# --------------------------
class KernelGCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, sigma=1.0):
        super().__init__()
        self.linear = nn.Linear(in_feats, out_feats)
        self.sigma = sigma
        nn.init.xavier_uniform_(self.linear.weight)

    def rbf_kernel(self, X):
        # Compute pairwise RBF kernel
        sq_norms = (X**2).sum(dim=1).unsqueeze(1)
        dist2 = sq_norms + sq_norms.t() - 2 * torch.matmul(X, X.t())
        K = torch.exp(-dist2 / (2 * self.sigma**2))
        return K

    def forward(self, X, A_norm):
        # Apply kernel
        K = self.rbf_kernel(X)
        h = torch.matmul(A_norm, K)  # message passing using kernel
        h = self.linear(h)
        return F.relu(h)

# --------------------------
# KernelGCN Model
# --------------------------
class KernelGCN(nn.Module):
    def __init__(self, in_feats, hidden_feats):
        super().__init__()
        self.layer1 = KernelGCNLayer(in_feats, hidden_feats)
        self.layer2 = KernelGCNLayer(hidden_feats, hidden_feats)

    def forward(self, X, A_norm):
        h = self.layer1(X, A_norm)
        h = F.dropout(h, 0.3, training=self.training)
        h = self.layer2(h, A_norm)
        return h  # embeddings for link prediction

# --------------------------
# Link Prediction via Dot Product
# --------------------------
def link_predict(embeddings, edge_idx):
    emb_i = embeddings[edge_idx[:, 0]]
    emb_j = embeddings[edge_idx[:, 1]]
    scores = torch.sum(emb_i * emb_j, dim=1)
    return torch.sigmoid(scores)

# --------------------------
# Prepare edges
# --------------------------
pos_edges = np.array(np.where(adj.numpy() == 1)).T
num_pos = len(pos_edges)
neg_edges = np.array(np.where(adj.numpy() == 0)).T
neg_edges = neg_edges[np.random.choice(len(neg_edges), num_pos, replace=False)]

edges = np.concatenate([pos_edges, neg_edges], axis=0)
labels = np.concatenate([np.ones(num_pos), np.zeros(num_pos)], axis=0)

train_idx, test_idx = train_test_split(np.arange(len(edges)), test_size=0.2, random_state=42, stratify=labels)
train_edges = torch.tensor(edges[train_idx], dtype=torch.long)
train_labels = torch.tensor(labels[train_idx], dtype=torch.float32)
test_edges = torch.tensor(edges[test_idx], dtype=torch.long)
test_labels = torch.tensor(labels[test_idx], dtype=torch.float32)

# --------------------------
# Training
# --------------------------
model = KernelGCN(in_feats=2, hidden_feats=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.BCELoss()
num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    embeddings = model(X_tensor, A_norm)
    scores = link_predict(embeddings, train_edges)
    loss = criterion(scores, train_labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0 or epoch == 0:
        model.eval()
        with torch.no_grad():
            test_scores = link_predict(embeddings, test_edges)
            pred = (test_scores > 0.5).float()
            acc = (pred == test_labels).float().mean() * 100
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

# --------------------------
# Final Test Accuracy
# --------------------------
model.eval()
with torch.no_grad():
    embeddings = model(X_tensor, A_norm)
    test_scores = link_predict(embeddings, test_edges)
    pred = (test_scores > 0.5).float()
    acc = (pred == test_labels).float().mean() * 100

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))

# --------------------------
# Hypergraph construction (simple fully connected for demo)
# --------------------------
# Each node connected to all other nodes in a single hyperedge
H = torch.ones((num_nodes, 1))

# Edge_index: fully connected graph
edge_index_list = []
for i in range(num_nodes):
    for j in range(i + 1, num_nodes):
        edge_index_list.append([i, j])
        edge_index_list.append([j, i])
edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()

# --------------------------
# DRNL Node Labeling
# --------------------------
def drnl_node_label(edge_index, src, dst, num_nodes):
    dist_to_src = torch.full((num_nodes,), num_nodes, dtype=torch.long)
    dist_to_dst = torch.full((num_nodes,), num_nodes, dtype=torch.long)

    # BFS for src
    dist_to_src[src] = 0
    queue = [src]
    d = 0
    while queue:
        d += 1
        next_q = []
        for u in queue:
            neighbors = edge_index[1][edge_index[0]==u]
            for v in neighbors:
                if dist_to_src[v] > d:
                    dist_to_src[v] = d
                    next_q.append(v)
        queue = next_q

    # BFS for dst
    dist_to_dst[dst] = 0
    queue = [dst]
    d = 0
    while queue:
        d += 1
        next_q = []
        for u in queue:
            neighbors = edge_index[1][edge_index[0]==u]
            for v in neighbors:
                if dist_to_dst[v] > d:
                    dist_to_dst[v] = d
                    next_q.append(v)
        queue = next_q

    drnl_labels = 1 + torch.min(dist_to_src, dist_to_dst) + \
                  (dist_to_src + dist_to_dst)//2 * ((dist_to_src + dist_to_dst)//2 + ((dist_to_src + dist_to_dst) % 2) - 1)
    drnl_labels[src] = 1
    drnl_labels[dst] = 1
    return drnl_labels.float().unsqueeze(1)

# --------------------------
# SEAL subgraph extraction
# --------------------------
def extract_subgraph(edge_index, num_nodes, src, dst, k=1):
    nodes = set([src, dst])
    frontier = set([src, dst])
    for _ in range(k):
        next_frontier = set()
        for u in frontier:
            neighbors = edge_index[1][edge_index[0]==u].tolist()
            next_frontier.update(neighbors)
        nodes.update(next_frontier)
        frontier = next_frontier
    nodes = list(nodes)

    mask = torch.isin(edge_index[0], torch.tensor(nodes)) & torch.isin(edge_index[1], torch.tensor(nodes))
    sub_edge_index = edge_index[:, mask]

    node_mapping = {old: new for new, old in enumerate(nodes)}
    sub_edge_index = torch.tensor([[node_mapping[int(i)] for i in sub_edge_index[0]],
                                   [node_mapping[int(i)] for i in sub_edge_index[1]]], dtype=torch.long)
    return nodes, sub_edge_index

# --------------------------
# SEAL GNN
# --------------------------
from torch_geometric.nn import GCNConv, global_mean_pool

class SEAL_GNN(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden_feats)
        self.conv2 = GCNConv(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, 0.3, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        h = global_mean_pool(h, torch.zeros(x.size(0), dtype=torch.long))
        return self.fc(h)

# --------------------------
# Train/Test Split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)

# --------------------------
# Training Loop
# --------------------------
model = SEAL_GNN(in_feats=X_tensor.shape[1]+1, hidden_feats=32, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()
num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    losses = []
    for idx in train_idx:
        dst = np.random.choice(num_nodes)
        nodes, sub_edge_index = extract_subgraph(edge_index, num_nodes, idx, dst, k=1)
        sub_x = X_tensor[nodes]
        drnl = drnl_node_label(sub_edge_index, nodes.index(idx), nodes.index(dst), len(nodes))
        sub_x = torch.cat([sub_x, drnl], dim=1)
        label = y_tensor[idx].unsqueeze(0)

        out = model(sub_x, sub_edge_index)
        loss = criterion(out, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Evaluate
    model.eval()
    accs = []
    with torch.no_grad():
        for idx in test_idx:
            dst = np.random.choice(num_nodes)
            nodes, sub_edge_index = extract_subgraph(edge_index, num_nodes, idx, dst, k=1)
            sub_x = X_tensor[nodes]
            drnl = drnl_node_label(sub_edge_index, nodes.index(idx), nodes.index(dst), len(nodes))
            sub_x = torch.cat([sub_x, drnl], dim=1)
            label = y_tensor[idx].unsqueeze(0)
            out = model(sub_x, sub_edge_index)
            pred = out.argmax(dim=1)
            accs.append((pred == label).float().item())
    model.train()
    print(f"Epoch {epoch+1:02d} | Loss: {np.mean(losses):.4f} | Test Acc: {np.mean(accs)*100:.2f}%")

print("\nSEAL Final Test Accuracy: {:.2f}%".format(np.mean(accs)*100))


# --------------------------

adj = np.ones((num_nodes, num_nodes)) - np.eye(num_nodes)
adj_sparse = sp.csr_matrix(adj)
edge_index, _ = from_scipy_sparse_matrix(adj_sparse)

# --------------------------
# VGAE Encoder
# --------------------------
class VGAEEncoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv_mu = GCNConv(2 * out_channels, out_channels)
        self.conv_logvar = GCNConv(2 * out_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        mu = self.conv_mu(x, edge_index)
        logvar = self.conv_logvar(x, edge_index)
        return mu, logvar

# --------------------------
# Prepare VGAE model
# --------------------------
out_channels = 16
encoder = VGAEEncoder(in_channels=X_tensor.shape[1], out_channels=out_channels)
model = VGAE(encoder)

# --------------------------
# Train/test split for edges
# --------------------------
data_tensor = X_tensor
train_mask, test_mask = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)

# --------------------------
# Optimizer
# --------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# --------------------------
# Training VGAE
# --------------------------
num_epochs = 20
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    z = model.encode(X_tensor, edge_index)
    loss = model.recon_loss(z, edge_index) + (1 / num_nodes) * model.kl_loss()
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f}")

# --------------------------
# Node embeddings
# --------------------------
model.eval()
with torch.no_grad():
    z = model.encode(X_tensor, edge_index)
    embeddings = z.numpy()

print("\n VGAE Node Embeddings Shape:", embeddings.shape)

# --------------------------


X_emb = torch.tensor(embeddings, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)

train_X, test_X = X_emb[train_mask], X_emb[test_mask]
train_y, test_y = y_tensor[train_mask], y_tensor[test_mask]

clf = nn.Sequential(
    nn.Linear(out_channels, 16),
    nn.ReLU(),
    nn.Linear(16, 2)
)

optimizer_clf = torch.optim.Adam(clf.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

for epoch in range(20):
    clf.train()
    optimizer_clf.zero_grad()
    out = clf(train_X)
    loss = criterion(out, train_y)
    loss.backward()
    optimizer_clf.step()

    clf.eval()
    with torch.no_grad():
        pred = clf(test_X).argmax(dim=1)
        acc = (pred == test_y).float().mean() * 100
    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.2f}%")

print("\nFinal Test Accuracy: {:.2f}%".format(acc.item()))

# --------------------------
# Build simple adjacency for class-based hypergraph
# --------------------------
# Connect nodes of the same class
adj = np.zeros((num_nodes, num_nodes))
for c in [0, 1]:
    idx = np.where(y == c)[0]
    for i in idx:
        adj[i, idx] = 1
np.fill_diagonal(adj, 0)  # no self-loops
adj = torch.tensor(adj, dtype=torch.float32)

# --------------------------
# Subgraph extraction & node labeling
# --------------------------
def extract_subgraph(u, v, adj, X):
    """
    Extract 1-hop subgraph around nodes u and v
    and label nodes based on distances to u/v
    """
    neighbors_u = torch.where(adj[u] > 0)[0].tolist()
    neighbors_v = torch.where(adj[v] > 0)[0].tolist()
    sub_nodes = list(set([u, v] + neighbors_u + neighbors_v))
    sub_X = X[sub_nodes]

    # Node labeling: 1 if target, 0 if not connected, 2 if neighbor
    labels = []
    for n in sub_nodes:
        if n == u or n == v:
            labels.append(1)
        elif n in neighbors_u or n in neighbors_v:
            labels.append(2)
        else:
            labels.append(0)
    labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    sub_X_labeled = torch.cat([sub_X, labels], dim=1)
    return sub_nodes, sub_X_labeled

# --------------------------
# GraphSAGE layer
# --------------------------
class GraphSAGE_Layer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.fc = nn.Linear(in_feats * 2, out_feats)

    def forward(self, X, adj_sub):
        # Aggregate neighbor features
        neighbor_sum = torch.matmul(adj_sub, X)
        h = torch.cat([X, neighbor_sum], dim=1)
        return F.relu(self.fc(h))

# --------------------------
# Full GraphSAGE model
# --------------------------
class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.layer1 = GraphSAGE_Layer(in_feats, hidden_feats)
        self.layer2 = GraphSAGE_Layer(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats * 2, num_classes)

    def forward(self, X_sub, adj_sub, u_idx, v_idx):
        h = self.layer1(X_sub, adj_sub)
        h = self.layer2(h, adj_sub)
        # Link prediction by combining embeddings of u and v
        h_u = h[u_idx]
        h_v = h[v_idx]
        h_link = torch.cat([h_u, h_v], dim=0)
        logits = self.fc(h_link.unsqueeze(0))
        return logits

# --------------------------
# Prepare train/test links
# --------------------------
all_links = [(i, j) for i in range(num_nodes) for j in range(i+1, num_nodes)]
labels_links = [1 if adj[i,j]==1 else 0 for i,j in all_links]

train_links, test_links, y_train_links, y_test_links = train_test_split(
    all_links, labels_links, test_size=0.2, random_state=42, stratify=labels_links
)

# --------------------------
# Training
# --------------------------
in_feats = X_tensor.shape[1] + 1  # add label feature
hidden_feats = 32
num_classes = 2

model = GraphSAGE(in_feats, hidden_feats, num_classes)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for idx, (u, v) in enumerate(train_links):
        sub_nodes, X_sub = extract_subgraph(u, v, adj, X_tensor)
        # build sub-adjacency
        node_idx_map = {n:i for i,n in enumerate(sub_nodes)}
        adj_sub = adj[sub_nodes][:, sub_nodes]
        u_idx = node_idx_map[u]
        v_idx = node_idx_map[v]

        logits = model(X_sub, adj_sub, u_idx, v_idx)
        label = torch.tensor([y_train_links[idx]], dtype=torch.long)
        loss = criterion(logits, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Evaluate
    model.eval()
    correct = 0
    with torch.no_grad():
        for idx, (u, v) in enumerate(test_links):
            sub_nodes, X_sub = extract_subgraph(u, v, adj, X_tensor)
            node_idx_map = {n:i for i,n in enumerate(sub_nodes)}
            adj_sub = adj[sub_nodes][:, sub_nodes]
            u_idx = node_idx_map[u]
            v_idx = node_idx_map[v]

            logits = model(X_sub, adj_sub, u_idx, v_idx)
            pred = torch.argmax(logits, dim=1).item()
            if pred == y_test_links[idx]:
                correct += 1
    acc = correct / len(test_links) * 100
    print(f"Epoch {epoch+1:02d} | Loss: {total_loss/len(train_links):.4f} | Test Acc: {acc:.2f}%")



# --------------------------
# Build adjacency for S-VGAE
# --------------------------
adj = np.zeros((num_nodes, num_nodes))
for c in [0, 1]:
    idx = np.where(y == c)[0]
    for i in idx:
        adj[i, idx] = 1
np.fill_diagonal(adj, 0)
adj = torch.tensor(adj, dtype=torch.float32)

# Normalize adjacency (D^-0.5 A D^-0.5)
D = torch.diag(adj.sum(dim=1) ** -0.5)
A_norm = D @ adj @ D

# --------------------------
# S-VGAE Encoder
# --------------------------
class Encoder(nn.Module):
    def __init__(self, in_feats, hidden_feats, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_feats, hidden_feats)
        self.fc_mu = nn.Linear(hidden_feats, latent_dim)
        self.fc_logvar = nn.Linear(hidden_feats, latent_dim)

    def forward(self, X, A_norm):
        h = F.relu(A_norm @ self.fc1(X))
        mu = A_norm @ self.fc_mu(h)
        logvar = A_norm @ self.fc_logvar(h)
        return mu, logvar

# --------------------------
# Reparameterization trick
# --------------------------
def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

# --------------------------
# S-VGAE Decoder
# --------------------------
def decode(Z):
    # Inner product for link prediction
    A_pred = torch.sigmoid(Z @ Z.t())
    return A_pred

# --------------------------
# Model & Optimizer
# --------------------------
in_feats = X_tensor.shape[1]
hidden_feats = 32
latent_dim = 16

encoder = Encoder(in_feats, hidden_feats, latent_dim)
optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)
num_epochs = 20

# Binary cross-entropy loss for adjacency reconstruction
def loss_function(A_pred, A, mu, logvar):
    BCE = F.binary_cross_entropy(A_pred, A)
    # KL divergence
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# --------------------------
# Training
# --------------------------
for epoch in range(num_epochs):
    encoder.train()
    optimizer.zero_grad()
    mu, logvar = encoder(X_tensor, A_norm)
    Z = reparameterize(mu, logvar)
    A_pred = decode(Z)
    loss = loss_function(A_pred, adj, mu, logvar)
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        # Compute accuracy on adjacency reconstruction
        pred = (A_pred > 0.5).float()
        correct = (pred == adj).float().sum()
        acc = correct / (num_nodes * num_nodes) * 100
    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f} | Acc: {acc:.2f}%")


# --------------------------
# Build adjacency matrix (label-based)
# --------------------------
adj = np.zeros((num_nodes, num_nodes))
for c in [0, 1]:
    idx = np.where(y == c)[0]
    for i in idx:
        adj[i, idx] = 1
np.fill_diagonal(adj, 0)
adj = torch.tensor(adj, dtype=torch.float32)

# Degree normalization
D = torch.diag(adj.sum(dim=1) ** -0.5)
A_norm = D @ adj @ D

# --------------------------
# GIN Layer
# --------------------------
class GINLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_feats, out_feats),
            nn.ReLU(),
            nn.Linear(out_feats, out_feats)
        )
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, X, A_norm):
        h = (1 + self.eps) * X + torch.matmul(A_norm, X)
        return self.mlp(h)

# --------------------------
# GAT Layer
# --------------------------
class GATLayer(nn.Module):
    def __init__(self, in_feats, out_feats, heads=1):
        super().__init__()
        self.W = nn.Linear(in_feats, out_feats * heads, bias=False)
        self.attn = nn.Parameter(torch.Tensor(1, heads, out_feats * 2))
        self.heads = heads
        nn.init.xavier_uniform_(self.attn)

    def forward(self, X, adj):
        h = self.W(X).view(X.size(0), self.heads, -1)
        N = X.size(0)
        a_input = torch.cat([h.repeat(1, 1, N).view(N, N, self.heads, -1),
                             h.repeat(1, N, 1).view(N, N, self.heads, -1)], dim=-1)
        e = F.leaky_relu((a_input * self.attn).sum(dim=-1))
        attention = torch.softmax(e.masked_fill(adj == 0, float('-inf')), dim=1)
        h_out = torch.einsum("ijk,ijkm->im", attention, a_input[..., :h.size(-1)])
        return F.elu(h_out)

# --------------------------
# Full Model: GIN -> GAT -> Classification
# --------------------------
class GIN_GAT(nn.Module):
    def __init__(self, in_feats, hidden_feats, num_classes):
        super().__init__()
        self.gin1 = GINLayer(in_feats, hidden_feats)
        self.gat1 = GATLayer(hidden_feats, hidden_feats)
        self.fc = nn.Linear(hidden_feats, num_classes)

    def forward(self, X, A_norm, adj):
        h = self.gin1(X, A_norm)
        h = F.relu(h)
        h = self.gat1(h, adj)
        return self.fc(h)

# --------------------------
# Train/Test Split
# --------------------------
train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42, stratify=y)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[train_idx] = True
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask[test_idx] = True

# --------------------------
# Training
# --------------------------
model = GIN_GAT(in_feats=2, hidden_feats=32, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()
num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    logits = model(X_tensor, A_norm, adj)
    loss = criterion(logits[train_mask], y_tensor[train_mask])
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        pred = torch.argmax(logits[test_mask], dim=1)
        acc = (pred == y_tensor[test_mask]).float().mean() * 100
    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f} | Test Acc: {acc:.2f}%")

print(" Training complete")