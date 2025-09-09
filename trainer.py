import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset, ZINC
from torch_geometric.data import DataLoader
from torch_geometric.transforms import Compose, NormalizeFeatures
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, mean_absolute_error
from model import GNNPlus, create_gnn_plus_model, train_gnn_plus

# Import the GNN+ implementation from the previous artifact
# from gnn_plus_implementation import GNNPlus, create_gnn_plus_model, train_gnn_plus

def load_dataset(dataset_name):
    """Load and prepare various datasets"""
    
    if dataset_name.upper() == 'ZINC':
        # Load ZINC dataset
        train_dataset = ZINC(root='./data/ZINC', subset=True, split='train')
        val_dataset = ZINC(root='./data/ZINC', subset=True, split='val')
        test_dataset = ZINC(root='./data/ZINC', subset=True, split='test')
        
        dataset_info = {
            'num_node_features': train_dataset.num_node_features,
            'num_edge_features': train_dataset.num_edge_features,
            'num_classes': 1,  # Regression task
            'task_type': 'regression'
        }
        
        return train_dataset, val_dataset, test_dataset, dataset_info
    
    elif dataset_name.upper() in ['MUTAG', 'PROTEINS', 'IMDB-BINARY', 'COLLAB']:
        # Load TU datasets
        dataset = TUDataset(root=f'./data/{dataset_name}', name=dataset_name,
                           transform=NormalizeFeatures())
        
        # Split dataset
        torch.manual_seed(42)
        dataset = dataset.shuffle()
        
        train_size = int(0.8 * len(dataset))
        val_size = int(0.1 * len(dataset))
        
        train_dataset = dataset[:train_size]
        val_dataset = dataset[train_size:train_size + val_size]
        test_dataset = dataset[train_size + val_size:]
        
        dataset_info = {
            'num_node_features': dataset.num_node_features,
            'num_edge_features': dataset.num_edge_features if hasattr(dataset, 'num_edge_features') else 0,
            'num_classes': dataset.num_classes,
            'task_type': 'classification'
        }
        
        return train_dataset, val_dataset, test_dataset, dataset_info
    
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")

def evaluate_model_performance(model, test_loader, device):
    """Evaluate model and return appropriate metrics"""
    model.eval()
    predictions = []
    targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            
            if model.task_type == 'classification':
                pred = out.argmax(dim=1).cpu().numpy()
                predictions.extend(pred)
            else:  # regression
                pred = out.squeeze().cpu().numpy()
                predictions.extend(pred)
            
            targets.extend(batch.y.cpu().numpy())
    
    if model.task_type == 'classification':
        accuracy = accuracy_score(targets, predictions)
        return {'accuracy': accuracy}
    else:
        mae = mean_absolute_error(targets, predictions)
        return {'mae': mae}

def run_experiment(dataset_name, gnn_type='gcn', num_runs=5):
    """Run complete experiment with multiple random seeds"""
    
    print(f"\nRunning experiment: {dataset_name} with {gnn_type.upper()}+")
    print("=" * 60)
    
    # Load dataset
    train_dataset, val_dataset, test_dataset, dataset_info = load_dataset(dataset_name)
    
    print(f"Dataset info:")
    print(f"  - Number of graphs: {len(train_dataset) + len(val_dataset) + len(test_dataset)}")
    print(f"  - Node features: {dataset_info['num_node_features']}")
    print(f"  - Edge features: {dataset_info.get('num_edge_features', 0)}")
    print(f"  - Classes: {dataset_info['num_classes']}")
    print(f"  - Task type: {dataset_info['task_type']}")
    
    # Model configuration based on dataset and paper recommendations
    if dataset_name.upper() == 'ZINC':
        model_config = {
            'gnn_type': gnn_type,
            'hidden_dim': 64 if gnn_type == 'gcn' else 80,
            'num_layers': 12,
            'task_type': 'regression',
            'use_edge_features': True,
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': True,
            'pe_dim': 32 if gnn_type == 'gcn' else 20,
            'dropout': 0.0 if gnn_type in ['gcn', 'gin'] else 0.05,
            'pooling': 'add' if gnn_type in ['gcn', 'gatedgcn'] else 'sum'
        }
        training_config = {
            'lr': 0.001,
            'epochs': 500,  # Reduced for demo
            'batch_size': 32,
            'weight_decay': 1e-5
        }
    else:
        # Configuration for other datasets
        model_config = {
            'gnn_type': gnn_type,
            'hidden_dim': 64,
            'num_layers': 4,
            'task_type': dataset_info['task_type'],
            'use_edge_features': dataset_info.get('num_edge_features', 0) > 0,
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': True,
            'pe_dim': 16,
            'dropout': 0.1,
            'pooling': 'mean'
        }
        training_config = {
            'lr': 0.001,
            'epochs': 200,
            'batch_size': 32,
            'weight_decay': 1e-5
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    results = []
    
    for run in range(num_runs):
        print(f"\nRun {run + 1}/{num_runs}")
        print("-" * 30)
        
        # Set random seeds
        torch.manual_seed(run)
        np.random.seed(run)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=training_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=training_config['batch_size'], shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=training_config['batch_size'], shuffle=False)
        
        # Create model
        model = create_gnn_plus_model(dataset_info, model_config)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Train model
        trained_model, best_val_metric = train_gnn_plus(
            model, train_loader, val_loader, training_config, device
        )
        
        # Save the trained model
        model_filename = f"saved_models/{dataset_name}_{gnn_type}_run{run+1}.pt"
        torch.save(trained_model.state_dict(), model_filename)
        print(f"Model saved to {model_filename}")
        
        # Evaluate on test set
        test_metrics = evaluate_model_performance(trained_model, test_loader, device)
        results.append(test_metrics)
        
        if dataset_info['task_type'] == 'classification':
            print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        else:
            print(f"Test MAE: {test_metrics['mae']:.4f}")
    
    # Compute statistics
    print(f"\nFinal Results ({num_runs} runs):")
    print("=" * 40)
    
    if dataset_info['task_type'] == 'classification':
        accuracies = [r['accuracy'] for r in results]
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        print(f"Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"Best run: {max(accuracies):.4f}")
    else:
        maes = [r['mae'] for r in results]
        mean_mae = np.mean(maes)
        std_mae = np.std(maes)
        print(f"MAE: {mean_mae:.4f} ± {std_mae:.4f}")
        print(f"Best run: {min(maes):.4f}")
    
    return results

def compare_gnn_variants(dataset_name='MUTAG', num_runs=3):
    """Compare different GNN+ variants on the same dataset"""
    
    print(f"\nComparing GNN+ variants on {dataset_name}")
    print("=" * 60)
    
    variants = ['gcn', 'gin', 'gatedgcn']
    all_results = {}
    
    for variant in variants:
        print(f"\nTesting {variant.upper()}+...")
        results = run_experiment(dataset_name, variant, num_runs)
        all_results[variant] = results
    
    # Compare results
    print(f"\nComparison Summary for {dataset_name}:")
    print("=" * 50)
    
    _, _, _, dataset_info = load_dataset(dataset_name)
    
    for variant in variants:
        results = all_results[variant]
        if dataset_info['task_type'] == 'classification':
            accuracies = [r['accuracy'] for r in results]
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            print(f"{variant.upper()}+: {mean_acc:.4f} ± {std_acc:.4f}")
        else:
            maes = [r['mae'] for r in results]
            mean_mae = np.mean(maes)
            std_mae = np.std(maes)
            print(f"{variant.upper()}+: {mean_mae:.4f} ± {std_mae:.4f}")
    
    return all_results

def run_ablation_study(dataset_name='MUTAG', gnn_type='gcn', num_runs=3):
    """Run ablation study to understand the contribution of each component"""
    
    print(f"\nAblation Study: {dataset_name} with {gnn_type.upper()}")
    print("=" * 60)
    
    # Load dataset for configuration
    _, _, _, dataset_info = load_dataset(dataset_name)
    
    # Define different configurations for ablation
    configurations = {
        'Full GNN+': {
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': True,
            'use_edge_features': dataset_info.get('num_edge_features', 0) > 0
        },
        'No Normalization': {
            'use_normalization': False,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': True,
            'use_edge_features': dataset_info.get('num_edge_features', 0) > 0
        },
        'No Residual': {
            'use_normalization': True,
            'use_residual': False,
            'use_ffn': True,
            'use_pe': True,
            'use_edge_features': dataset_info.get('num_edge_features', 0) > 0
        },
        'No FFN': {
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': False,
            'use_pe': True,
            'use_edge_features': dataset_info.get('num_edge_features', 0) > 0
        },
        'No PE': {
            'use_normalization': True,
            'use_residual': True,
            'use_ffn': True,
            'use_pe': False,
            'use_edge_features': dataset_info.get('num_edge_features', 0) > 0
        },
        'Vanilla GNN': {
            'use_normalization': False,
            'use_residual': False,
            'use_ffn': False,
            'use_pe': False,
            'use_edge_features': False
        }
    }
    
    ablation_results = {}
    
    for config_name, config_changes in configurations.items():
        print(f"\nTesting configuration: {config_name}")
        print("-" * 40)
        
        # Create base model configuration
        base_config = {
            'gnn_type': gnn_type,
            'hidden_dim': 64,
            'num_layers': 4,
            'task_type': dataset_info['task_type'],
            'pe_dim': 16,
            'dropout': 0.1,
            'pooling': 'mean'
        }
        
        # Update with ablation-specific changes
        model_config = {**base_config, **config_changes}
        
        # Run experiment with this configuration
        temp_results = []
        
        for run in range(num_runs):
            print(f"Run {run + 1}/{num_runs}... ", end="")
            
            # Set random seeds
            torch.manual_seed(run)
            np.random.seed(run)
            
            # Load dataset
            train_dataset, val_dataset, test_dataset, dataset_info = load_dataset(dataset_name)
            
            # Create data loaders
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
            
            # Create and train model
            model = create_gnn_plus_model(dataset_info, model_config)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            training_config = {
                'lr': 0.001,
                'epochs': 100,  # Reduced for ablation study
                'batch_size': 32,
                'weight_decay': 1e-5
            }
            
            trained_model, _ = train_gnn_plus(model, train_loader, val_loader, training_config, device)
            test_metrics = evaluate_model_performance(trained_model, test_loader, device)
            temp_results.append(test_metrics)
            
            if dataset_info['task_type'] == 'classification':
                print(f"Acc: {test_metrics['accuracy']:.3f}")
            else:
                print(f"MAE: {test_metrics['mae']:.3f}")
        
        ablation_results[config_name] = temp_results
    
    # Print ablation results
    print(f"\nAblation Study Results:")
    print("=" * 50)
    
    for config_name, results in ablation_results.items():
        if dataset_info['task_type'] == 'classification':
            accuracies = [r['accuracy'] for r in results]
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            print(f"{config_name:15s}: {mean_acc:.4f} ± {std_acc:.4f}")
        else:
            maes = [r['mae'] for r in results]
            mean_mae = np.mean(maes)
            std_mae = np.std(maes)
            print(f"{config_name:15s}: {mean_mae:.4f} ± {std_mae:.4f}")
    
    return ablation_results

def benchmark_datasets(gnn_type='gcn', num_runs=3):
    """Benchmark GNN+ on multiple datasets"""
    
    datasets = ['MUTAG', 'PROTEINS', 'IMDB-BINARY', 'ZINC']
    
    print(f"\nBenchmarking {gnn_type.upper()}+ on Multiple Datasets")
    print("=" * 70)
    
    all_benchmark_results = {}
    
    for dataset in datasets:
        print(f"\n{'='*20} {dataset} {'='*20}")
        try:
            results = run_experiment(dataset, gnn_type, num_runs)
            all_benchmark_results[dataset] = results
        except Exception as e:
            print(f"Error with dataset {dataset}: {str(e)}")
            all_benchmark_results[dataset] = None
    
    # Summary of all results
    print(f"\nBenchmark Summary ({gnn_type.upper()}+):")
    print("=" * 50)
    
    for dataset, results in all_benchmark_results.items():
        if results is None:
            print(f"{dataset:12s}: Failed")
            continue
            
        try:
            _, _, _, dataset_info = load_dataset(dataset)
            
            if dataset_info['task_type'] == 'classification':
                accuracies = [r['accuracy'] for r in results]
                mean_acc = np.mean(accuracies)
                std_acc = np.std(accuracies)
                print(f"{dataset:12s}: {mean_acc:.4f} ± {std_acc:.4f} (Accuracy)")
            else:
                maes = [r['mae'] for r in results]
                mean_mae = np.mean(maes)
                std_mae = np.std(maes)
                print(f"{dataset:12s}: {mean_mae:.4f} ± {std_mae:.4f} (MAE)")
        except Exception as e:
            print(f"{dataset:12s}: Error in summary - {str(e)}")
    
    return all_benchmark_results

def main():
    """Main function to run various experiments"""
    
    print("GNN+ Experimental Framework")
    print("=" * 70)
    print("This framework allows you to:")
    print("1. Run experiments on individual datasets")
    print("2. Compare different GNN+ variants")
    print("3. Perform ablation studies")
    print("4. Benchmark across multiple datasets")
    print()
    
    # Example usage:
    
    # 1. Single experiment
    print("Example 1: Single experiment on MUTAG")
    results = run_experiment('MUTAG', 'gcn', num_runs=2)
    
    # 2. Compare variants
    print("\nExample 2: Compare GNN variants on MUTAG")
    comparison_results = compare_gnn_variants('MUTAG', num_runs=2)
    
    # 3. Ablation study
    print("\nExample 3: Ablation study")
    ablation_results = run_ablation_study('MUTAG', 'gcn', num_runs=2)
    
    # 4. Multi-dataset benchmark
    print("\nExample 4: Multi-dataset benchmark")
    benchmark_results = benchmark_datasets('gcn', num_runs=1)
    
    print("\nExperiment framework completed!")

if __name__ == "__main__":
    main()