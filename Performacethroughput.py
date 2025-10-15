# -*- coding: utf-8 -*-


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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

def loss_function(A_pred, A, mu, logvar):
    BCE = F.binary_cross_entropy(A_pred, A)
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
        pred = (A_pred > 0.5).float()
        correct = (pred == adj).float().sum()
        acc = correct / (num_nodes * num_nodes)
    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f} | Accuracy: {acc*100:.2f}%")


# --------------------------
# Throughput & Delay Simulation
# --------------------------
# Base throughput per link (Mbps) and base delay (ms)
base_throughput_mbps = 25.0
base_delay_ms = 10.0

# Compute link prediction accuracy fraction
accuracy_frac = acc.item()

# Effective metrics for predicted links
effective_throughput = base_throughput_mbps * accuracy_frac
effective_delay = base_delay_ms / max(accuracy_frac, 1e-3)  # avoid division by zero

print(f"\nEffective throughput (accuracy-weighted): {effective_throughput:.2f} Mbps")
print(f"Effective packet delay (accuracy-weighted): {effective_delay:.2f} ms")

# Baseline metrics (all links active)
baseline_throughput = base_throughput_mbps
baseline_delay = base_delay_ms
print(f"Baseline throughput (all links): {baseline_throughput:.2f} Mbps")
print(f"Baseline packet delay (all links): {baseline_delay:.2f} ms")

# For simplicity, let's convert to numpy arrays
adj_np = adj.numpy()
pred_np = (A_pred > 0.5).float().numpy()

# --------------------------
#  per-link base values
# --------------------------
base_throughput_mbps_per_link = 25.0  # Mbps
base_delay_ms_per_link = 10.0         # ms

# --------------------------
# Predicted links
# --------------------------
num_pred_links = np.sum(pred_np)
if num_pred_links == 0:
    num_pred_links = 1  # avoid divide by zero

# Accuracy-weighted throughput and delay
correct_links = (pred_np == adj_np).astype(float)
accuracy_weight = np.sum(correct_links) / adj_np.size

throughput_pred = base_throughput_mbps_per_link * accuracy_weight
delay_pred = base_delay_ms_per_link / (accuracy_weight + 1e-6)

# --------------------------
# Baseline (all links)
# --------------------------
num_total_links = adj_np.size
throughput_base = base_throughput_mbps_per_link  # assume full connectivity
delay_base = base_delay_ms_per_link              # constant baseline

# --------------------------
# Print results
# --------------------------
print(f"Average throughput (predicted links, accuracy-weighted): {throughput_pred:.2f} Mbps")
print(f"Average packet delay (predicted links, accuracy-weighted): {delay_pred:.2f} ms")
print(f"Baseline throughput (all links): {throughput_base:.2f} Mbps")
print(f"Baseline packet delay (all links): {delay_base:.2f} ms")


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

# --------------------------
# Load data
# --------------------------

adj_UE_RU = np.random.randint(0, 2, size=(num_nodes, num_nodes))  # UE->RU connections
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


# --------------------------
# Throughput & Delay Evaluation for HetGCN
# --------------------------

# Assume per-link base throughput (Mbps) and base delay (ms)
base_throughput_mbps = 25.0  # example per-link throughput
base_delay_ms = 10.0         # example per-link delay

# Compute predicted links: use class 1 as "active/good" link
with torch.no_grad():
    logits = model(X_tensor, adj_UE_RU, adj_RU_UE)
    pred_classes = torch.argmax(logits, dim=1)  # 0 or 1

# Build predicted adjacency: only include predicted high-quality links
pred_adj = torch.zeros_like(adj_UE_RU)
for i in range(len(pred_classes)):
    if pred_classes[i] == 1:
        pred_adj[i] = adj_UE_RU[i]  # preserve actual edges for predicted active links

# Compute accuracy mask
correct_mask = (pred_adj == adj_UE_RU).float()
accuracy = correct_mask.sum() / (num_nodes * num_nodes)

# Accuracy-weighted throughput and delay
effective_throughput = base_throughput_mbps * accuracy.item()
effective_delay = base_delay_ms / max(accuracy.item(), 1e-6)  # avoid div-by-zero

# Baseline (all links active)
baseline_throughput = base_throughput_mbps
baseline_delay = base_delay_ms

print(f" Average throughput (predicted links, accuracy-weighted): {effective_throughput:.2f} Mbps")
print(f"Average packet delay (predicted links, accuracy-weighted): {effective_delay:.2f} ms")
print(f"Baseline throughput (all links): {baseline_throughput:.2f} Mbps")
print(f"Baseline packet delay (all links): {baseline_delay:.2f} ms")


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

print("\n Final Test Accuracy: {:.2f}%".format(acc.item()))

# --------------------------
# Step 8: Throughput & Delay Evaluation for HyperSAGE
# --------------------------


base_throughput_mbps = 25.0  # 
base_delay_ms = 10.0         #

# Predicted classes: 1 -> good link
pred_classes = torch.tensor(preds, dtype=torch.long)

# Build predicted adjacency: only include predicted high-quality links
pred_adj = torch.zeros_like(H, dtype=torch.float32)
for i in range(len(pred_classes)):
    if pred_classes[i] == 1:
        pred_adj[i] = H[i]  # preserve actual edges for predicted active links

# Compute accuracy-weighted factor
accuracy_mask = (pred_adj == H).float()
accuracy_factor = accuracy_mask.sum() / (H.numel())

# Effective throughput & delay
effective_throughput = base_throughput_mbps * accuracy_factor.item()
effective_delay = base_delay_ms / max(accuracy_factor.item(), 1e-6)  # avoid division by zero

# Baseline (all links active)
baseline_throughput = base_throughput_mbps
baseline_delay = base_delay_ms

print(f"Average throughput (predicted links, accuracy-weighted): {effective_throughput:.2f} Mbps")
print(f"Average packet delay (predicted links, accuracy-weighted): {effective_delay:.2f} ms")
print(f"Baseline throughput (all links): {baseline_throughput:.2f} Mbps")
print(f"Baseline packet delay (all links): {baseline_delay:.2f} ms")


# --------------------------
# Step 1: Class-based Hypergraph Construction
# --------------------------
# Each class forms a hyperedge connecting nodes of the same label
num_hyperedges = 2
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

# --------------------------
# Step 7: Throughput & Delay Evaluation
# --------------------------

# Base throughput (Mbps) and delay (ms) per link 
base_throughput_mbps = 25.0
base_delay_ms = 10.0

num_nodes = X_tensor.shape[0]

# Generate predicted adjacency matrix from HyperGNN predictions
pred_adj = torch.zeros((num_nodes, num_nodes))
for i in range(num_nodes):
    for j in range(i+1, num_nodes):
        link_pred = predict_link(i, j)
        pred_adj[i, j] = link_pred
        pred_adj[j, i] = link_pred  # symmetric

# Compute accuracy-weighted factor (fraction of correctly predicted links)
true_adj = H @ H.t()  # simple approximation: nodes in same hyperedge connected
true_adj = (true_adj > 0).float()
accuracy_mask = (pred_adj == true_adj).float()
accuracy_factor = accuracy_mask.sum() / (num_nodes * num_nodes)

# Effective throughput and delay
effective_throughput = base_throughput_mbps * accuracy_factor.item()
effective_delay = base_delay_ms / max(accuracy_factor.item(), 1e-6)  # avoid divide by zero

# Baseline (all links active)
baseline_throughput = base_throughput_mbps
baseline_delay = base_delay_ms

print(f"Average throughput (predicted links, accuracy-weighted): {effective_throughput:.2f} Mbps")
print(f" Average packet delay (predicted links, accuracy-weighted): {effective_delay:.2f} ms")
print(f"Baseline throughput (all links): {baseline_throughput:.2f} Mbps")
print(f"Baseline packet delay (all links): {baseline_delay:.2f} ms")