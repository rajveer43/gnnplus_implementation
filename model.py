import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, MessagePassing, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn.norm import BatchNorm
from torch_geometric.utils import add_self_loops, degree
import math
import numpy as np

class RandomWalkStructuralEncoding:
    """Random Walk Structural Encoding (RWSE) for positional encoding"""
    def __init__(self, walk_length=20):
        self.walk_length = walk_length
    
    def compute_rwse(self, edge_index, num_nodes):
        """Compute RWSE for a graph"""
        device = edge_index.device
        
        # Create adjacency matrix
        row, col = edge_index
        adj = torch.zeros(num_nodes, num_nodes, device=device)
        adj[row, col] = 1.0
        
        # Add self-loops and normalize
        adj = adj + torch.eye(num_nodes, device=device)
        deg = adj.sum(dim=1, keepdim=True)
        deg[deg == 0] = 1  # Avoid division by zero
        adj = adj / deg
        
        # Compute random walk probabilities
        rw_landing = torch.zeros(num_nodes, self.walk_length, device=device)
        current = torch.eye(num_nodes, device=device)
        
        for k in range(self.walk_length):
            rw_landing[:, k] = torch.diag(current)
            current = current @ adj
            
        return rw_landing

class GatedGCNConv(MessagePassing):
    """Gated Graph Convolutional Network Layer"""
    def __init__(self, in_channels, out_channels, edge_dim=None):
        super().__init__(aggr='add')
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.lin_node = nn.Linear(in_channels, out_channels)
        self.lin_edge = nn.Linear(in_channels, out_channels) if edge_dim is None else nn.Linear(edge_dim, out_channels)
        self.lin_gate = nn.Linear(in_channels * 2, out_channels)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        self.lin_node.reset_parameters()
        self.lin_edge.reset_parameters() 
        self.lin_gate.reset_parameters()
    
    def forward(self, x, edge_index, edge_attr=None):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)
    
    def message(self, x_i, x_j, edge_attr):
        gate = torch.sigmoid(self.lin_gate(torch.cat([x_i, x_j], dim=-1)))
        message = gate * self.lin_node(x_j)
        
        if edge_attr is not None:
            message = message + self.lin_edge(edge_attr)
            
        return message
    
    def update(self, aggr_out, x):
        return aggr_out + self.lin_node(x)

class FFN(nn.Module):
    """Feed-Forward Network module"""
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )
        self.norm = BatchNorm(out_dim)
        
    def forward(self, x):
        return self.norm(self.ffn(x) + x)

class GNNPlusLayer(nn.Module):
    """Enhanced GNN layer with all six techniques"""
    def __init__(self, gnn_type, in_dim, out_dim, edge_dim=None, 
                 use_edge_features=True, use_normalization=True, 
                 use_residual=True, use_ffn=True, dropout=0.1):
        super().__init__()
        
        self.use_edge_features = use_edge_features and edge_dim is not None
        self.use_normalization = use_normalization
        self.use_residual = use_residual
        self.use_ffn = use_ffn
        
        # Core GNN layer
        if gnn_type == 'gcn':
            self.gnn = GCNConv(in_dim, out_dim)
        elif gnn_type == 'gin':
            mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim * 2),
                nn.ReLU(),
                nn.Linear(out_dim * 2, out_dim)
            )
            self.gnn = GINConv(mlp)
        elif gnn_type == 'gatedgcn':
            self.gnn = GatedGCNConv(in_dim, out_dim, edge_dim)
        else:
            raise ValueError(f"Unsupported GNN type: {gnn_type}")
        
        # Edge feature projection
        if self.use_edge_features:
            self.edge_proj = nn.Linear(edge_dim, out_dim)
        
        # Normalization
        if self.use_normalization:
            self.norm = BatchNorm(out_dim)
        
        # Residual connection projection
        if self.use_residual and in_dim != out_dim:
            self.residual_proj = nn.Linear(in_dim, out_dim)
        else:
            self.residual_proj = None
        
        # FFN
        if self.use_ffn:
            self.ffn = FFN(out_dim, out_dim * 2, out_dim, dropout)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index, edge_attr=None):
        identity = x
        
        # Apply GNN layer
        if hasattr(self.gnn, 'forward') and 'edge_attr' in self.gnn.forward.__code__.co_varnames:
            if self.use_edge_features and edge_attr is not None:
                out = self.gnn(x, edge_index, edge_attr)
            else:
                out = self.gnn(x, edge_index)
        else:
            out = self.gnn(x, edge_index)
        
        # Apply normalization
        if self.use_normalization:
            out = self.norm(out)
        
        # Apply activation and dropout
        out = F.relu(out)
        out = self.dropout(out)
        
        # Apply residual connection
        if self.use_residual:
            if self.residual_proj is not None:
                identity = self.residual_proj(identity)
            out = out + identity
        
        # Apply FFN
        if self.use_ffn:
            out = self.ffn(out)
            
        return out

class GNNPlus(nn.Module):
    """GNN+ framework implementation"""
    def __init__(self, gnn_type, input_dim, hidden_dim, output_dim, num_layers,
                 edge_dim=None, num_classes=1, task_type='classification',
                 use_edge_features=True, use_normalization=True, 
                 use_residual=True, use_ffn=True, use_pe=True,
                 pe_dim=20, dropout=0.1, pooling='mean'):
        super().__init__()
        
        self.gnn_type = gnn_type.lower()
        self.num_layers = num_layers
        self.use_pe = use_pe
        self.task_type = task_type
        self.pooling = pooling
        
        # Positional encoding
        if self.use_pe:
            self.rwse = RandomWalkStructuralEncoding(pe_dim)
            self.pe_proj = nn.Linear(input_dim + pe_dim, hidden_dim)
            current_dim = hidden_dim
        else:
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            current_dim = hidden_dim
        
        # GNN layers
        self.gnn_layers = nn.ModuleList()
        
        # First layer
        self.gnn_layers.append(
            GNNPlusLayer(
                gnn_type=self.gnn_type,
                in_dim=current_dim,
                out_dim=hidden_dim,
                edge_dim=edge_dim,
                use_edge_features=use_edge_features,
                use_normalization=use_normalization,
                use_residual=use_residual,
                use_ffn=use_ffn,
                dropout=dropout
            )
        )
        
        # Hidden layers
        for _ in range(num_layers - 1):
            self.gnn_layers.append(
                GNNPlusLayer(
                    gnn_type=self.gnn_type,
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                    edge_dim=edge_dim,
                    use_edge_features=use_edge_features,
                    use_normalization=use_normalization,
                    use_residual=use_residual,
                    use_ffn=use_ffn,
                    dropout=dropout
                )
            )
        
        # Prediction head
        if task_type == 'classification':
            self.predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_classes)
            )
        else:  # regression
            self.predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, output_dim)
            )
    
    def forward(self, x, edge_index, edge_attr=None, batch=None):
        # Handle positional encoding
        if self.use_pe:
            # Compute RWSE for each graph in the batch
            if batch is not None:
                rwse_list = []
                batch_size = batch.max().item() + 1
                
                for i in range(batch_size):
                    mask = (batch == i)
                    if mask.sum() == 0:
                        continue
                    
                    # Extract subgraph
                    node_idx = torch.where(mask)[0]
                    edge_mask = torch.isin(edge_index[0], node_idx) & torch.isin(edge_index[1], node_idx)
                    sub_edge_index = edge_index[:, edge_mask]
                    
                    # Reindex edges
                    node_mapping = {old_idx.item(): new_idx for new_idx, old_idx in enumerate(node_idx)}
                    sub_edge_index = torch.tensor([
                        [node_mapping[sub_edge_index[0, j].item()], 
                         node_mapping[sub_edge_index[1, j].item()]]
                        for j in range(sub_edge_index.size(1))
                    ], dtype=torch.long, device=edge_index.device).T
                    
                    # Compute RWSE
                    num_nodes_sub = node_idx.size(0)
                    rwse = self.rwse.compute_rwse(sub_edge_index, num_nodes_sub)
                    rwse_list.append(rwse)
                
                # Concatenate RWSE
                pe_features = torch.cat(rwse_list, dim=0)
            else:
                # Single graph case
                pe_features = self.rwse.compute_rwse(edge_index, x.size(0))
            
            # Concatenate node features with PE
            x = torch.cat([x, pe_features], dim=-1)
            x = self.pe_proj(x)
        else:
            x = self.input_proj(x)
        
        # Apply GNN layers
        for layer in self.gnn_layers:
            x = layer(x, edge_index, edge_attr)
        
        # Graph-level pooling
        if batch is not None:
            if self.pooling == 'mean':
                graph_repr = global_mean_pool(x, batch)
            elif self.pooling == 'add' or self.pooling == 'sum':
                graph_repr = global_add_pool(x, batch)
            elif self.pooling == 'max':
                graph_repr = global_max_pool(x, batch)
            else:
                raise ValueError(f"Unsupported pooling: {self.pooling}")
        else:
            # Single graph - global pooling
            if self.pooling == 'mean':
                graph_repr = x.mean(dim=0, keepdim=True)
            elif self.pooling == 'add' or self.pooling == 'sum':
                graph_repr = x.sum(dim=0, keepdim=True)
            elif self.pooling == 'max':
                graph_repr = x.max(dim=0, keepdim=True)[0]
            else:
                raise ValueError(f"Unsupported pooling: {self.pooling}")
        
        # Prediction
        out = self.predictor(graph_repr)
        
        return out

# Example usage and training functions
def create_gnn_plus_model(dataset_info, model_config):
    """Create GNN+ model based on dataset and configuration"""
    return GNNPlus(
        gnn_type=model_config['gnn_type'],
        input_dim=dataset_info['num_node_features'],
        hidden_dim=model_config['hidden_dim'],
        output_dim=dataset_info['num_classes'],
        num_layers=model_config['num_layers'],
        edge_dim=dataset_info.get('num_edge_features', None),
        num_classes=dataset_info['num_classes'],
        task_type=model_config['task_type'],
        use_edge_features=model_config.get('use_edge_features', True),
        use_normalization=model_config.get('use_normalization', True),
        use_residual=model_config.get('use_residual', True),
        use_ffn=model_config.get('use_ffn', True),
        use_pe=model_config.get('use_pe', True),
        pe_dim=model_config.get('pe_dim', 20),
        dropout=model_config.get('dropout', 0.1),
        pooling=model_config.get('pooling', 'mean')
    )

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_samples = 0
    
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        
        if model.task_type == 'classification':
            loss = criterion(out, batch.y)
        else:  # regression
            loss = criterion(out.squeeze(), batch.y.float())
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch.y.size(0)
        total_samples += batch.y.size(0)
    
    return total_loss / total_samples

def evaluate(model, loader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    total_samples = 0
    correct = 0
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            
            if model.task_type == 'classification':
                loss = criterion(out, batch.y)
                pred = out.argmax(dim=1)
                correct += (pred == batch.y).sum().item()
            else:  # regression
                loss = criterion(out.squeeze(), batch.y.float())
            
            total_loss += loss.item() * batch.y.size(0)
            total_samples += batch.y.size(0)
    
    avg_loss = total_loss / total_samples
    
    if model.task_type == 'classification':
        accuracy = correct / total_samples
        return avg_loss, accuracy
    else:
        return avg_loss, None

# Example configuration for different datasets
DATASET_CONFIGS = {
    'ZINC': {
        'model_config': {
            'gnn_type': 'gcn',
            'hidden_dim': 64,
            'num_layers': 12,
            'task_type': 'regression',
            'use_edge_features': True,
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': True,
            'pe_dim': 32,
            'dropout': 0.0,
            'pooling': 'add'
        },
        'training_config': {
            'lr': 0.001,
            'epochs': 2000,
            'batch_size': 32,
            'weight_decay': 1e-5
        }
    },
    'MNIST': {
        'model_config': {
            'gnn_type': 'gcn',
            'hidden_dim': 60,
            'num_layers': 6,
            'task_type': 'classification',
            'use_edge_features': True,
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': False,
            'dropout': 0.15,
            'pooling': 'mean'
        },
        'training_config': {
            'lr': 0.0005,
            'epochs': 200,
            'batch_size': 16,
            'weight_decay': 1e-5
        }
    }
}

def train_gnn_plus(model, train_loader, val_loader, config, device):
    """Complete training pipeline"""
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config['lr'], 
        weight_decay=config['weight_decay']
    )
    
    if model.task_type == 'classification':
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.L1Loss()  # MAE for regression
    
    model = model.to(device)
    best_val_metric = float('inf') if model.task_type == 'regression' else 0
    
    for epoch in range(config['epochs']):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_metric = evaluate(model, val_loader, criterion, device)
        
        if model.task_type == 'classification':
            if val_metric > best_val_metric:
                best_val_metric = val_metric
                # Save best model
        else:
            if val_loss < best_val_metric:
                best_val_metric = val_loss
                # Save best model
        
        if epoch % 50 == 0:
            if model.task_type == 'classification':
                print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_metric:.4f}')
            else:
                print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, '
                      f'Val Loss: {val_loss:.4f}')
    
    return model, best_val_metric

if __name__ == "__main__":
    # Example usage
    print("GNN+ Framework Implementation")
    print("Supports GCN+, GIN+, and GatedGCN+ variants")
    print("Ready to use with PyTorch Geometric datasets")