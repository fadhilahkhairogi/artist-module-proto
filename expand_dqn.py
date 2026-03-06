import torch
import torch.nn as nn
import os
import sys


current_dir = os.path.dirname(os.path.abspath(__file__))
actor_dir = os.path.join(current_dir, "chess_actor")
sys.path.append(actor_dir)

from workflow_controller.graph import create_example_nl2sql_workflow_default

def perform_dqn_surgery(old_checkpoint_path, new_checkpoint_path):
    print(f"Loading old checkpoint from {old_checkpoint_path}...")
    checkpoint = torch.load(old_checkpoint_path, map_location='cpu')
    
    old_node_to_idx = checkpoint.get('node_to_idx', None)
    if old_node_to_idx is None:
        raise ValueError("Could not find 'node_to_idx' in the checkpoint. Cannot perform surgery reliably.")
    
    old_num_nodes = len(old_node_to_idx)
    

    print("Building new workflow graph (assumes you have modified graph.py)...")
    new_graph = create_example_nl2sql_workflow_default()
    new_node_to_idx = {node_id: idx for idx, node_id in enumerate(new_graph.nodes.keys())}
    new_num_nodes = len(new_node_to_idx)
    
    print(f"Old node count: {old_num_nodes}")
    print(f"New node count: {new_num_nodes}")
    
    if old_num_nodes == new_num_nodes:
        print("Warning: Node counts are identical. Are you sure you added new nodes to graph.py?")
    

    q_state = checkpoint['q_network_state_dict']
    

    old_fc1_weight = q_state['fc1.weight']
    hidden_dim = old_fc1_weight.shape[0]
    plm_dim = 768


    new_input_dim = 2 * new_num_nodes + plm_dim
    stdv_fc1 = 1. / (new_input_dim ** 0.5)
    new_fc1_weight = torch.FloatTensor(hidden_dim, new_input_dim).uniform_(-stdv_fc1, stdv_fc1)
    
    old_q_weight = q_state['q_values.weight']
    hidden_dim_half = old_q_weight.shape[1]
    stdv_q = 1. / (hidden_dim_half ** 0.5)
    new_q_weight = torch.FloatTensor(new_num_nodes, hidden_dim_half).uniform_(-stdv_q, stdv_q)
    new_q_bias = torch.FloatTensor(new_num_nodes).uniform_(-stdv_q, stdv_q)
    

    mapped_nodes = 0
    for node_id, old_idx in old_node_to_idx.items():
        if node_id in new_node_to_idx:
            new_idx = new_node_to_idx[node_id]
            mapped_nodes += 1
            
            new_fc1_weight[:, new_idx] = old_fc1_weight[:, old_idx]
            new_fc1_weight[:, new_num_nodes + new_idx] = old_fc1_weight[:, old_num_nodes + old_idx]
            
            new_q_weight[new_idx, :] = old_q_weight[old_idx, :]
            new_q_bias[new_idx] = q_state['q_values.bias'][old_idx]
        else:
            print(f"  [!] Node '{node_id}' existed in old graph but is missing from the new graph.")
            

    new_fc1_weight[:, 2 * new_num_nodes:] = old_fc1_weight[:, 2 * old_num_nodes:]
    
    print(f"Successfully mapped {mapped_nodes}/{old_num_nodes} old nodes to the new graph.")
    print(f"Added {new_num_nodes - mapped_nodes} entirely new node structures.")
    

    q_state['fc1.weight'] = new_fc1_weight
    q_state['q_values.weight'] = new_q_weight
    q_state['q_values.bias'] = new_q_bias
    
    checkpoint['q_network_state_dict'] = q_state
    

    checkpoint['node_to_idx'] = new_node_to_idx
    
    if 'optimizer_state_dict' in checkpoint:
        checkpoint['optimizer_state_dict'] = None

    torch.save(checkpoint, new_checkpoint_path)
    print(f"\nSurgery Complete! Saved compatible model to {new_checkpoint_path}")
    print("You can now safely resume training using this new checkpoint.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python expand_dqn.py <old_checkpoint.pt> <new_checkpoint.pt>")
        sys.exit(1)
        
    old_ckpt = sys.argv[1]
    new_ckpt = sys.argv[2]
    perform_dqn_surgery(old_ckpt, new_ckpt)
