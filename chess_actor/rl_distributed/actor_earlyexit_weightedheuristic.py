##start edit
import sklearn
##end edit
import torch
from typing import Dict, List, Optional, Any
import random
import logging
import threading
import time
import grpc
import json
import pickle
import asyncio

# Import from other modules
from app.task import Task
from workflow_controller.graph import WorkflowGraph
from workflow_controller.workflow_executor import WorkflowExecutor, FunctionServiceClient
from rl_distributed.rl import DQN, StateEncoder, Experience, ExperienceBatch

# Import generated protobuf modules
from idl.python import actor_learner_pb2, actor_learner_pb2_grpc


class LearnerRPCClient:
    """RPC client for communicating with the learner"""

    def __init__(self, learner_address: str = "localhost:50052"):
        self.learner_address = learner_address
        self.channel = None
        self.stub = None

    def connect(self):
        """Establish connection to learner"""
        self.channel = grpc.insecure_channel(self.learner_address)
        self.stub = actor_learner_pb2_grpc.LearnerServiceStub(self.channel)
        logging.info(f"Connected to learner at {self.learner_address}")

    def disconnect(self):
        """Close connection to learner"""
        if self.channel:
            self.channel.close()
            logging.info("Disconnected from learner")

    def send_experiences(self, experiences: List[Experience],
                         actor_id: int) -> bool:
        """Send experiences to learner via RPC"""
        try:
            if not self.stub:
                logging.error("RPC client not connected")
                return False

            # Convert experiences to protobuf format
            experience_protos = []
            for exp in experiences:
                # Serialize state_graph_part and next_state_graph_part as JSON
                state_json = json.dumps(exp.state_graph_part)
                next_state_json = json.dumps(exp.next_state_graph_part)

                exp_proto = actor_learner_pb2.Experience(
                    state_graph_part=state_json,
                    task_question=exp.task_question,
                    action=exp.action,
                    reward=float(exp.reward),
                    next_state_graph_part=next_state_json,
                    done=bool(exp.done),
                    available_actions=exp.available_actions,
                    next_available_actions=exp.next_available_actions)
                experience_protos.append(exp_proto)

            # Create RPC request
            request = actor_learner_pb2.SendExperiencesRequest(
                actor_id=actor_id,
                experiences=experience_protos,
                timestamp=time.time())

            # Send via RPC with timeout
            response = self.stub.SendExperiences(request, timeout=30)

            if response.success:
                logging.debug(
                    f"Successfully sent {len(experiences)} experiences")
                return True
            else:
                logging.warning(
                    f"Failed to send experiences: {response.message}")
                return False

        except grpc.RpcError as e:
            logging.error(
                f"RPC error sending experiences: {e.code()}: {e.details()}")
            return False
        except Exception as e:
            logging.error(f"Failed to send experiences via RPC: {e}")
            return False

    def get_model_weights(self, actor_id: int) -> Optional[Dict]:
        """Get latest model weights from learner via RPC"""
        try:
            if not self.stub:
                logging.error("RPC client not connected")
                return None

            # Create RPC request
            request = actor_learner_pb2.GetModelWeightsRequest(
                actor_id=actor_id, timestamp=time.time())

            # Make RPC call with timeout
            response = self.stub.GetModelWeights(request, timeout=30)

            if response.has_update:
                # Deserialize model weights from bytes
                try:
                    # The model_weights field contains serialized tensor data
                    weights_data = pickle.loads(response.model_weights)

                    # Convert back to proper tensor format
                    state_encoder_dict = {}
                    for k, v in weights_data['state_encoder'].items():
                        if isinstance(v, list):
                            state_encoder_dict[k] = torch.tensor(v)
                        else:
                            state_encoder_dict[k] = torch.tensor(
                                v) if not isinstance(v, torch.Tensor) else v

                    q_network_dict = {}
                    for k, v in weights_data['q_network'].items():
                        if isinstance(v, list):
                            q_network_dict[k] = torch.tensor(v)
                        else:
                            q_network_dict[k] = torch.tensor(
                                v) if not isinstance(v, torch.Tensor) else v

                    return {
                        'state_encoder': state_encoder_dict,
                        'q_network': q_network_dict,
                        'version': weights_data.get('version', 0)
                    }

                except Exception as e:
                    logging.error(f"Failed to deserialize model weights: {e}")
                    return None
            else:
                # No update available
                logging.debug(
                    f"No model weight updates available for actor {actor_id}")
                return None

        except grpc.RpcError as e:
            logging.error(
                f"RPC error getting model weights: {e.code()}: {e.details()}")
            return None
        except Exception as e:
            logging.error(f"Failed to get model weights via RPC: {e}")
            return None

    def register_actor(self, actor_id: int, metadata: Dict = None) -> bool:
        """Register actor with learner"""
        try:
            if not self.stub:
                logging.error("RPC client not connected")
                return False

            # Create RPC request
            metadata_map = metadata or {}
            request = actor_learner_pb2.RegisterActorRequest(
                actor_id=actor_id,
                metadata=metadata_map,
                timestamp=time.time())

            # Make RPC call with timeout
            response = self.stub.RegisterActor(request, timeout=10)

            if response.success:
                logging.info(
                    f"Actor {actor_id} registered successfully: {response.message}"
                )
                return True
            else:
                logging.error(
                    f"Failed to register actor {actor_id}: {response.message}")
                return False

        except grpc.RpcError as e:
            logging.error(
                f"RPC error registering actor: {e.code()}: {e.details()}")
            return False
        except Exception as e:
            logging.error(f"Failed to register actor via RPC: {e}")
            return False

    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()


# Actor class with RPC communication
class Actor:
    """Actor for collecting experiences with RPC communication to learner"""

    def __init__(self,
                 actor_id: int,
                 workflow_graph: WorkflowGraph,
                 workflow_executor: WorkflowExecutor,
                 learner_address: str = "localhost:50052",
                 epsilon: float = 1.0,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01,
                 device: str = None,
                 batch_size: int = 32,
                 model_update_interval: int = 1):

        self.actor_id = actor_id
        self.workflow_graph = workflow_graph
        self.workflow_executor = workflow_executor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.model_update_interval = model_update_interval

        # RPC client
        self.rpc_client = LearnerRPCClient(learner_address)
        self.is_connected = False

        # Device selection
        if device is not None:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # Local copy of the state encoder and q-network for inference
        self.state_encoder = StateEncoder(workflow_graph,
                                          device=str(self.device))
        input_dim = self.state_encoder.get_feature_dim()
        self.q_network = DQN(input_dim=input_dim,
                             num_nodes=len(self.state_encoder.node_to_idx),
                             device=str(self.device))

        # Move models to device
        self.state_encoder.to(self.device)
        self.q_network.to(self.device)

        self.node_to_idx = self.state_encoder.node_to_idx
        self.idx_to_node = {
            idx: node_id
            for node_id, idx in self.node_to_idx.items()
        }

        # Local experience buffer for batching
        self.local_buffer = []

        # Stats tracking
        self.episodes_completed = 0
        self.last_model_update = 0

        # START EDIT
        # Hard limits mapping question_id -> fastest successful total completion time
        self.best_total_time_tracker = {}
        
        # Heuristic Tracker mapping question_id -> prev_node -> next_node -> [success_count, total_visits]
        self.heuristic_tracker = {}
        # END EDIT

    async def initialize(self):
        """Initialize RPC connection and register with learner"""
        try:
            self.rpc_client.connect()
            success = self.rpc_client.register_actor(
                self.actor_id, metadata={'device': str(self.device)})
            if success:
                self.is_connected = True
                logging.info(
                    f"Actor {self.actor_id} successfully connected to learner")
            else:
                logging.error(
                    f"Actor {self.actor_id} failed to register with learner")

        except Exception as e:
            logging.error(f"Actor {self.actor_id} initialization failed: {e}")
            self.is_connected = False

    async def cleanup(self):
        """Cleanup RPC connection"""
        if self.rpc_client:
            self.rpc_client.disconnect()
        self.is_connected = False

    def update_model_weights(self, state_dict: Dict):
        """Update local model with weights from learner"""
        try:
            self.state_encoder.load_state_dict(state_dict['state_encoder'])
            self.q_network.load_state_dict(state_dict['q_network'])

            # Ensure models are on correct device after loading
            self.state_encoder.to(self.device)
            self.q_network.to(self.device)

            # Update epsilon
            self.epsilon = max(self.epsilon_min,
                               self.epsilon * self.epsilon_decay)

            logging.info(
                f"Actor {self.actor_id}: Updated model weights. New epsilon: {self.epsilon:.4f}"
            )

        except Exception as e:
            logging.error(
                f"Actor {self.actor_id}: Failed to update model weights: {e}")

    def select_action(self, state_graph_part: Dict[str,
                                                   Any], task_question: str,
                      task_id: int, available_actions: List[str]) -> str:
        """Select action using epsilon-greedy policy"""
        valid_actions = [a for a in available_actions if a in self.node_to_idx]
        if not valid_actions:
            raise ValueError("No valid actions available")

        if random.random() < self.epsilon:
            # START EDIT: Annealed Heuristic Exploration
            # Instead of uniform random, we use historical success rates to bias the random roll away from barren nodes
            if task_id in self.heuristic_tracker and state_graph_part.get('current_node') in self.heuristic_tracker[task_id]:
                current_node = state_graph_part['current_node']
                weights = []
                
                for action in valid_actions:
                    if action in self.heuristic_tracker[task_id][current_node]:
                        successes, visits = self.heuristic_tracker[task_id][current_node][action]
                        # Calculate success ratio
                        ratio = successes / visits if visits > 0 else 0.5
                        
                        # Soft Annealing Base: Add tiny base weight (0.05) so it never hits 0% chance
                        # "Hopeless Nodes" (ratio near 0) will have ~0.05 probability weight
                        # "Good Nodes" (ratio near 1.0) will have 1.05 probability weight
                        weights.append(ratio + 0.05)
                    else:
                        # Unknown nodes get an optimistic starting weight
                        weights.append(1.0)
                        
                return random.choices(valid_actions, weights=weights, k=1)[0]
            else:
                # Fallback to uniform random if no heuristic data exists for this state yet
                return random.choice(valid_actions)
            # END EDIT

        with torch.no_grad():
            state_tensor = self.state_encoder.encode_state(
                state_graph_part, task_question).unsqueeze(0)
            # Ensure state tensor is on the correct device
            state_tensor = state_tensor.to(self.device)
            q_values = self.q_network(state_tensor).squeeze()

            masked_q_values = torch.full_like(q_values, float('-inf'))
            for action in valid_actions:
                masked_q_values[self.node_to_idx[action]] = q_values[
                    self.node_to_idx[action]]

            best_action_idx = masked_q_values.argmax().item()
            # if task_id in [0, 1]:
            #     logging.info(
            #         f"Task Id: {task_id} Masked Q-values: {masked_q_values}, "
            #         f"best_action: {self.idx_to_node[best_action_idx]}, "
            #         f"{state_graph_part['current_node']}, {state_graph_part['executed_nodes']}"
            #     )
            return self.idx_to_node[best_action_idx]

    ##start edit
    # def calculate_reward(self, current_node_time_cost: float,
    #                      is_successful_episode: bool,
    #                      is_done_step: bool) -> float:
    #     """Calculate reward for current step"""
    #     reward = -current_node_time_cost * 0.5  # Per-step time penalty
    #     if is_done_step:
    #         if is_successful_episode:
    #             reward += 100.0
    #         else:
    #             reward -= 100.0
    #     return reward

    def calculate_reward(self, current_node_time_cost: float,
                         is_successful_episode: bool,
                         is_done_step: bool,
                         total_latency: float = 0.0) -> float:
        """Calculate reward for current step"""
        reward = -current_node_time_cost * 0.5  # Per-step time penalty
        if is_done_step:
            if is_successful_episode:
                try:
                    import json
                    import os
                    base_path = os.path.dirname(os.path.abspath(__file__))
                    json_path = os.path.join(base_path, "..", "..", "empirical_latency_results.json")
                    with open(json_path, 'r') as f:
                        empirical_data = json.load(f)
                    
                    high_latency = empirical_data["high_latency_execution"]["empirical_latency_seconds"]
                    delta_latency = high_latency - total_latency
                    
                    k = 10.0  # Coefficient k
                    terminal_reward = (delta_latency * k) / 2.0
                    
                    if terminal_reward < 0:
                        terminal_reward = 500.0
                        
                    reward += terminal_reward
                except Exception as e:
                    logging.warning(f"Could not load telemetry empirical data: {e}")
                    reward += 100.0
            else:
                reward -= 100.0
        return reward
    ##end edit

    async def collect_episode_experience(self, task: Task) -> List[Experience]:
        """Collect experience from a single episode"""
        episode_trajectory_raw = []
        success = True
        tracer = self.workflow_executor.tracer
        state = tracer.start_execution(
            task=task, session_id=f"actor_{self.actor_id}_{task.question_id}")
        await tracer.execute_node("START")
        current_state_rl = tracer.current_state.to_rl_state()

        while not tracer.is_execution_complete():
            prev_state_rl = current_state_rl

            # START EDIT
            # Hard Cutoff: Time moves strictly forward. If current time is ALREADY higher than the fastest 
            # successful FULL execution for this query, it's mathematically impossible to be the new best path.
            if task.question_id in self.best_total_time_tracker:
                best_known_time = self.best_total_time_tracker[task.question_id]
                if tracer.current_state.total_execution_time > best_known_time:
                    # Soft prune: we break execution but don't force `success=False` (-500).
                    # We let the latency penalty (e.g. -20s) act directly on the DQN to smoothly discourage it
                    break
            # END EDIT

            available_actions = tracer.get_available_actions()
            if not available_actions:
                success = False
                break

            action_nodes = [a[0] for a in available_actions]
            selected_action = self.select_action(prev_state_rl, task.question,
                                                 task.question_id,
                                                 action_nodes)

            episode_trajectory_raw.append({
                'state_graph_part': prev_state_rl,
                'action': selected_action,
                'available_actions': action_nodes
            })

            result = await tracer.execute_node(selected_action)
            if not result.success:
                success = False
                break
            current_state_rl = tracer.current_state.to_rl_state()

        if not success:
            return []

        # Process trajectory into experiences
        overall_episode_successful = tracer.execution_success()

        # For debugging
        executed_node_count = len(tracer.current_state.executed_nodes)
        # Core logic
        if executed_node_count <= 7 and task.question_id == 1:
            if random.random() < 0.90:  # 90% probability
                overall_episode_successful = False
        elif executed_node_count > 7 and task.question_id == 1:
            overall_episode_successful = True

        experiences = []

        for i, step_data in enumerate(episode_trajectory_raw):
            is_done_step = (i == len(episode_trajectory_raw) - 1)
            node_time_cost = tracer.current_state.execution_history[
                i + 1].execution_time if i + 1 < len(
                    tracer.current_state.execution_history) else 0.0
            ##start edit
            # immediate_reward = self.calculate_reward(
            #     node_time_cost, overall_episode_successful, is_done_step)
            total_latency = tracer.current_state.total_execution_time
            immediate_reward = self.calculate_reward(
                node_time_cost, overall_episode_successful, is_done_step, total_latency)
            ##end edit

            next_state_rl = episode_trajectory_raw[
                i + 1]['state_graph_part'] if i + 1 < len(
                    episode_trajectory_raw
                ) else tracer.current_state.to_rl_state()
            next_available_actions = episode_trajectory_raw[
                i + 1]['available_actions'] if i + 1 < len(
                    episode_trajectory_raw) else []

            experience = Experience(
                state_graph_part=step_data['state_graph_part'],
                task_question=task.question,
                action=step_data['action'],
                reward=immediate_reward,
                next_state_graph_part=next_state_rl,
                done=is_done_step,
                available_actions=step_data['available_actions'],
                next_available_actions=next_available_actions)

            experiences.append(experience)

        if task.question_id in [0, 1]:
            path = tracer.current_state.executed_nodes
            metrics = tracer.calculate_execution_metrics()
            logging.info(
                f"Task Id: {task.question_id} Path length: {len(path)}, "
                f"Execution Time: {metrics['total_time']:.2f}s, "
                f"Executed Nodes: {state.executed_nodes}\n"
                f"Result: {overall_episode_successful}")

        # START EDIT
        # Update the query's total time boundary only if execution COMPLETELY succeeds (reaches END & Correct)
        if overall_episode_successful:
            final_time = tracer.current_state.total_execution_time
            if task.question_id not in self.best_total_time_tracker:
                self.best_total_time_tracker[task.question_id] = final_time
            else:
                self.best_total_time_tracker[task.question_id] = min(
                    self.best_total_time_tracker[task.question_id], final_time
                )

        # Update the Heuristic Tracker for all transitions made in this episode
        if task.question_id not in self.heuristic_tracker:
            self.heuristic_tracker[task.question_id] = {}
            
        for i in range(len(episode_trajectory_raw)):
            current_transition = episode_trajectory_raw[i]
            prev_node = current_transition['state_graph_part'].get('current_node', 'START')
            chosen_action = current_transition['action']
            
            if prev_node not in self.heuristic_tracker[task.question_id]:
                self.heuristic_tracker[task.question_id][prev_node] = {}
                
            if chosen_action not in self.heuristic_tracker[task.question_id][prev_node]:
                # [success_count, total_visits]
                self.heuristic_tracker[task.question_id][prev_node][chosen_action] = [0, 0]
                
            # Log specific node visit
            self.heuristic_tracker[task.question_id][prev_node][chosen_action][1] += 1
            
            # Log success if the overall episode was successful
            if overall_episode_successful:
                self.heuristic_tracker[task.question_id][prev_node][chosen_action][0] += 1
        # END EDIT

        return experiences

    async def send_experiences(self, experiences: List[Experience]) -> bool:
        """Send experiences to learner via RPC"""
        if not self.is_connected or not experiences:
            return False

        try:
            success = self.rpc_client.send_experiences(experiences,
                                                       self.actor_id)
            if success:
                logging.debug(
                    f"Actor {self.actor_id}: Sent {len(experiences)} experiences"
                )
            else:
                logging.warning(
                    f"Actor {self.actor_id}: Failed to send experiences")
            return success

        except Exception as e:
            logging.error(
                f"Actor {self.actor_id}: Error sending experiences: {e}")
            return False

    def check_for_model_updates(self) -> bool:
        """Check for and apply model updates from learner via RPC"""
        if not self.is_connected:
            return False

        try:
            weights = self.rpc_client.get_model_weights(self.actor_id)
            if weights:
                self.update_model_weights(weights)
                self.last_model_update = self.episodes_completed
                return True
            return False

        except Exception as e:
            logging.error(
                f"Actor {self.actor_id}: Error checking for model updates: {e}"
            )
            return False

    async def run_episodes(self, tasks: List[Task], num_episodes: int):
        """Run episodes and collect experiences with RPC communication"""
        if not self.is_connected:
            logging.error(f"Actor {self.actor_id}: Not connected to learner")
            return

        logging.info(
            f"Actor {self.actor_id} starting with {len(tasks)} tasks for {num_episodes} episodes"
        )

        for episode in range(num_episodes):
            self.episodes_completed = episode

            # Check for model updates periodically
            if episode % self.model_update_interval == 0:
                self.check_for_model_updates()

            # Select random task
            task = random.choice(tasks)

            # Collect experience (synchronous part)
            experiences = self.collect_episode_experience(task)

            # Add to local buffer
            self.local_buffer.extend(experiences)

            # Send batch when buffer is full
            if len(self.local_buffer) >= self.batch_size:
                batch_to_send = self.local_buffer[:self.batch_size]
                self.local_buffer = self.local_buffer[self.batch_size:]

                # Send synchronously
                self.send_experiences(batch_to_send)

        # Send remaining experiences
        if self.local_buffer:
            self.send_experiences(self.local_buffer)

        logging.info(
            f"Actor {self.actor_id} completed {num_episodes} episodes")

    async def start(self, tasks: List[Task], num_episodes: int):
        """Asynchronous entry point for running the actor's lifecycle."""
        try:
            await self.initialize()
            if self.is_connected:
                await self.run_episodes(tasks, num_episodes)
        except Exception as e:
            logging.error(f"Actor {self.actor_id} encountered an error: {e}")
        finally:
            await self.cleanup()


# Example usage and helper functions
class ActorManager:
    """Manager for multiple actors with RPC communication"""

    def __init__(self, learner_address: str = "localhost:50053"):
        self.learner_address = learner_address
        self.actors: List[Actor] = []

    def create_actor(self, actor_id: int, workflow_graph: WorkflowGraph,
                     workflow_executor: WorkflowExecutor, **kwargs) -> Actor:
        """Create a new actor with RPC communication"""
        actor = Actor(actor_id=actor_id,
                      workflow_graph=workflow_graph,
                      workflow_executor=workflow_executor,
                      learner_address=self.learner_address,
                      **kwargs)
        self.actors.append(actor)
        return actor

    async def run_all_actors_async(self, tasks: List[Task], num_episodes: int):
        """Run all actors concurrently on a single event loop."""

        # Create a list of coroutine tasks, one for each actor
        actor_tasks = []
        for actor in self.actors:
            # Create a task from the actor's start() coroutine
            task = asyncio.create_task(actor.start(tasks, num_episodes))
            actor_tasks.append(task)

        # Wait for all actor tasks to complete concurrently
        logging.info(f"Running {len(self.actors)} actors concurrently...")
        await asyncio.gather(*actor_tasks)
        logging.info("All actors have completed their episodes.")


def load_dataset(path):
    """
    Load a dataset from a JSON file containing a list of question objects.
    
    Args:
        path (str): Path to the JSON file
        
    Returns:
        list: List of dictionaries containing question data
    """
    with open(path, 'r', encoding='utf-8') as file:
        tasks = json.load(file)

    # Generate question_id if missing (needed for train.json)
    for idx, t in enumerate(tasks):
        if "question_id" not in t:
            t["question_id"] = idx

    dataset = [Task(t) for t in tasks]
    # dataset = dataset[:100]  # Limit to first 100 tasks for testing
    return dataset


async def main():
    # Example usage
    from workflow_controller.graph import create_example_nl2sql_workflow, create_example_nl2sql_workflow2

    # Create workflow and dataset
    graph = create_example_nl2sql_workflow()

    dataset = load_dataset(
        "D:/Fadhil/Pelajaran/Riset/ACE/RESEARCH/ARTIST/BIRD/data/train/train.json"
    )

    # dataset = load_dataset(
    #     "/home/jiayuan/nl2sql/chess_function_service2/data/train/train_with_ids.json"
    # )

    manager = ActorManager(learner_address="localhost:50050")

    function_service_client_ports = []
    for port in range(55050, 55055):
        function_service_client_ports.append(port)

    rpc_clients = []
    for port in function_service_client_ports:
        rpc_client = FunctionServiceClient(port=port)
        rpc_clients.append(rpc_client)

    # Create actors
    for i in range(0, 5):  # Example: create 4 actors
        manager.create_actor(actor_id=i,
                             workflow_graph=graph,
                             workflow_executor=WorkflowExecutor(
                                 workflow_graph=graph,
                                 rpc_client=rpc_clients[i % len(rpc_clients)]))

    # Run them all concurrently
    await manager.run_all_actors_async(tasks=dataset, num_episodes=50000)


if __name__ == "__main__":
    # Setup logging, etc.
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Start the single event loop to run everything
    asyncio.run(main())
