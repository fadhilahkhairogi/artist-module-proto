import json
import random
import time
import asyncio
import os
import sys

# Setup Python Path to ensure internal ARTIST modules load properly
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_PATH)
sys.path.append(os.path.join(BASE_PATH, "chess_actor"))

from app.task import Task
from workflow_controller.graph import WorkflowGraph, Node, Edge, NodeType, FunctionName, NodeConfig
from workflow_controller.workflow_executor import WorkflowExecutor, FunctionServiceClient

def build_linear_workflow_from_config(config: dict) -> WorkflowGraph:
    """
    Constructs a valid WorkflowGraph sequentially from a dictionary of selected module names.
    This replaces the missing `create_workflow_from_config` in the test suite.
    """
    graph = WorkflowGraph()
    
    # We must explicitly define the mappings for the executor to understand what standard 
    # function to call on the microservice for each dynamically chosen node variant
    FUNCTION_MAPPING = {
        "keyword_extraction": (NodeType.LLM_CALL, FunctionName.KEYWORD_EXTRACTION),
        "entity_retrieval": (NodeType.DATA_RETRIEVAL, FunctionName.ENTITY_RETRIEVAL),
        "context_retrieval": (NodeType.DATA_RETRIEVAL, FunctionName.CONTEXT_RETRIEVAL),
        "column_filter": (NodeType.LLM_CALL, FunctionName.COLUMN_FILTERING),
        "table_selection": (NodeType.LLM_CALL, FunctionName.TABLE_SELECTION),
        "column_selection": (NodeType.LLM_CALL, FunctionName.COLUMN_SELECTION),
        "candidate_gen": (NodeType.LLM_CALL, FunctionName.CANDIDATE_GENERATION),
        "revision": (NodeType.LLM_CALL, FunctionName.REVISION)
    }
    
    # Mapping of how to construct the specific configurations based on the node name
    def get_node_config(node_name: str) -> NodeConfig:
        model = "gemini-2.5-pro" if "large" in node_name else "gemini-2.5-flash-lite" if "small" in node_name else "gemini-2.5-flash"
        template_name = ""
        parser_name = ""
        custom_params = {}
        
        if "keyword" in node_name: template_name = "keyword_extraction"
        elif "entity" in node_name: template_name = "entity_retrieval"
        elif "context" in node_name: 
            template_name = "context_retrieval"
            if "k3" in node_name: custom_params["top_k"] = 3
            elif "k5" in node_name: custom_params["top_k"] = 5
            elif "k10" in node_name: custom_params["top_k"] = 10
            else: custom_params["top_k"] = 5
        elif "column_filter" in node_name: template_name = "column_filtering"
        elif "table_selection" in node_name: 
            template_name = "table_selection"
            custom_params = {"sampling_count": 1, "mode": "ask_model"}
        elif "column_selection" in node_name: 
            template_name = "column_selection"
            custom_params = {"sampling_count": 1, "mode": "ask_model"}
        elif "candidate_gen" in node_name: 
            template_name = "dc_candidate_generation" if "dc" in node_name else "candidate_generation"
            parser_name = "generate_candidate_gemini_markdown_cot" if "dc" in node_name else ""
            custom_params = {"sampling_count": 1}
        elif "revision" in node_name: 
            template_name = "revision"
            custom_params = {"sampling_count": 1}
            
        return NodeConfig(model=model, temperature=0.0, template_name=template_name, parser_name=parser_name, custom_params=custom_params)

    # 1. Instantiate the nodes
    ordered_nodes = []
    
    # Process sequentially in the logical workflow order
    for phase_key, node_id in config.items():
        if node_id == "None" or not node_id:
            continue
            
        stage_base = "_".join(node_id.split("_")[:2]) if not node_id.startswith("revision") else "revision"
        node_type, func_name = FUNCTION_MAPPING.get(stage_base, (NodeType.LLM_CALL, None))
        
        node = Node(
            id=node_id,
            name=f"{phase_key.title()} ({node_id})",
            node_type=node_type,
            function_name=func_name,
            config=get_node_config(node_id)
        )
        ordered_nodes.append(node)
        graph.add_node(node)
        
    # Always append evaluation before END
    eval_node = Node(
        id="evaluation", name="Evaluation", node_type=NodeType.TOOL_CALL,
        function_name=FunctionName.EVALUATION,
        config=NodeConfig(model="gemini-2.5-pro", temperature=0.0, template_name="evaluation", custom_params={"sampling_count": 1})
    )
    ordered_nodes.append(eval_node)
    graph.add_node(eval_node)
        
    # 2. Build explicit sequential path edges START -> [Nodes...] -> END
    current_head = "START"
    for node in ordered_nodes:
        graph.add_edge(Edge(current_head, node.id, weight=1.0))
        current_head = node.id
        
    graph.add_edge(Edge(current_head, "END", weight=1.0))
    
    return graph

def load_dataset(path):
    """Load a dataset from a JSON file containing a list of question objects."""
    with open(path, 'r', encoding='utf-8') as f:
        tasks = json.load(f)
        
    for idx, t in enumerate(tasks):
        if "question_id" not in t:
            t["question_id"] = idx
            
    dataset = [Task(t) for t in tasks]
    return dataset

async def execute_path_empirical(config: dict, task: Task, rpc_client) -> tuple[float, int]:
    """
    Executes a specific workflow configuration sequentially and returns 
    (latency_seconds, executed_module_count)
    """
    # Create the graph sequentially
    graph = build_linear_workflow_from_config(config)
    executor = WorkflowExecutor(workflow_graph=graph, rpc_client=rpc_client)
    
    tracer = executor.tracer
    tracer.start_execution(task=task, session_id="empirical_test_1")
    
    # Initialize START node
    await tracer.execute_node("START")
    
    modules_executed = 0
    start_time = time.time()
    
    # Simple sequential runner loop (executes exact path dictated by the graph)
    while not tracer.is_execution_complete():
        available_actions = tracer.get_available_actions()
        if not available_actions:
            break
            
        # For a hardcoded graph from config, there is typically only 1 valid deterministic action forward
        action_nodes = [a[0] for a in available_actions]
        
        # In a fully sequential mapped graph, picking the first available edge continues the chain
        selected_action = action_nodes[0]
        
        result = await tracer.execute_node(selected_action)
        modules_executed += 1
        
        if not result.success:
            print(f"Node execution failed at {selected_action}. Reason: {result.error}")
            print("Halting path early.")
            with open("error_log.txt", "a") as ef: #test
                ef.write(f"Node execution failed at {selected_action}. Reason: {result.error}\n")#test
            break
            
    end_time = time.time()
    total_latency = end_time - start_time
    
    # START TEST Try to grab the final generated SQL from candidate_generation or revision if it completed
    final_sql = None
    if tracer.current_state and tracer.current_state.accumulated_outputs:
        outputs = tracer.current_state.accumulated_outputs
        ##start edit
        # The gRPC server returns the full state dict as accumulated_outputs[node_id].
        # The SQL is inside state["keys"]["execution_history"][-1]["SQL"]
        # Scan all nodes, prioritizing revision > candidate_gen
        def extract_sql_from_state(state_dict):
            """Extract SQL from a node's returned state dict."""
            try:
                exec_history = state_dict.get("keys", {}).get("execution_history", [])
                # Search backwards through execution history for any entry with "SQL" key
                for entry in reversed(exec_history):
                    if isinstance(entry, dict) and "SQL" in entry:
                        return entry["SQL"]
            except Exception:
                pass
            return None

        # Priority: revision nodes first, then candidate_generation nodes, then anything
        for key in outputs:
            if "revision" in key:
                sql = extract_sql_from_state(outputs[key]) if isinstance(outputs[key], dict) else None
                if sql:
                    final_sql = sql
                    break
        if final_sql is None:
            for key in outputs:
                if "candidate_gen" in key:
                    sql = extract_sql_from_state(outputs[key]) if isinstance(outputs[key], dict) else None
                    if sql:
                        final_sql = sql
                        break
        if final_sql is None:
            for key in outputs:
                if isinstance(outputs[key], dict):
                    sql = extract_sql_from_state(outputs[key])
                    if sql:
                        final_sql = sql
                        break
        print(f"  [DEBUG] accumulated_outputs keys: {list(outputs.keys())}")
        ##end edit
    
    return total_latency, modules_executed, final_sql
    # END START TEST Try to grab the final generated SQL from candidate_generation or revision if it completed

async def main():
    # 1. Load Extremes Configuration
    config_path = os.path.join(BASE_PATH, "latency_extremes.json")
    if not os.path.exists(config_path):
        print(f"Error: Could not find {config_path}. Run execution_time_exp.py first.")
        return
        
    with open(config_path, "r") as f:
        extremes = json.load(f)
        
    # We strip 'None' or empty elements out of paths to provide a valid config dict to graph builder
    def clean_config(raw_dict):
        return {k: v for k, v in raw_dict.items() if v and v != "None"}
        
    # Gracefully handle both the old JSON format (flat) and the new format (nested under "path")
    low_data = extremes["low_latency_model"]
    low_config = clean_config(low_data.get("path", low_data))
    
    high_data = extremes["high_latency_model"]
    high_config = clean_config(high_data.get("path", high_data))
    
    # 2. Select a Random Seeded Training Task
    random.seed(42) # Fixed seed for reproducibility
    # random.seed(21) # Fixed seed for reproducibility
    dataset_path = "D:/Fadhil/Pelajaran/Riset/ACE/RESEARCH/ARTIST/BIRD/data/train/train.json"
    
    print(f"Loading dataset from: {dataset_path}")
    dataset = load_dataset(dataset_path)
    test_task = random.choice(dataset)
    
    print(f"\n--- Selected Task ---")
    print(f"Question ID: {test_task.question_id}")
    print(f"Question: {test_task.question}")
    print(f"Database: {test_task.db_id}")
    
    # 3. Setup RPC Client (Assume default local actor training port 55050 is open)
    # Be sure to have chess_module_service running locally!
    port = 55050 
    rpc_client = FunctionServiceClient(port=port)
    
    print(f"\nEvaluating Low Latency Path...")
    low_latency, low_modules, low_sql = await execute_path_empirical(low_config, test_task, rpc_client)
    
    print(f"Evaluating High Latency Path...")
    high_latency, high_modules, high_sql = await execute_path_empirical(high_config, test_task, rpc_client)
    
    # 4. Save results payload
    results = {
        "task_id": test_task.question_id,
        "query": test_task.question,
        "database_id": test_task.db_id,
        "low_latency_execution": {
            "path_config": low_config,
            "empirical_latency_seconds": round(low_latency, 3),
            "modules_executed": low_modules,
            "final_generated_sql": low_sql
        },
        "high_latency_execution": {
            "path_config": high_config,
            "empirical_latency_seconds": round(high_latency, 3),
            "modules_executed": high_modules,
            "final_generated_sql": high_sql
        }
    }
    
    output_file = os.path.join(BASE_PATH, "empirical_latency_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
        
    print("\n=== Empirical Results ===")
    print(json.dumps(results, indent=2))
    print(f"\nSaved empirical latency data to {output_file}")

if __name__ == "__main__":
    asyncio.run(main())
