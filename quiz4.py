import pandas as pd
import numpy as np

def sarsa_policy_evaluation(csv_file, eta=0.1, gamma=0.9, initial_q_value=1.0):
    """
    Implement SARSA algorithm to evaluate the policy from given data.
    Uses the equation: Q̂π(s,a) ← (1-η)Q̂π(s,a) + η[r + γQ̂π(s',a')]
    
    Args:
        csv_file: Path to CSV file containing SARSA data
        eta: Learning rate η (default 0.1)
        gamma: Discount factor γ (default 0.9)
        initial_q_value: Initial Q-value for all state-action pairs (default 1.0)
    
    Returns:
        Dictionary containing Q-values for all state-action pairs
    """
    
    # Read the CSV data
    df = pd.read_csv(csv_file)
    
    # The CSV has duplicate columns, so we need to process it carefully
    # Extract unique episodes and their data from both sets of columns
    episodes_data = []
    
    # Process episodes from the first set of columns
    for episode_num in range(1, 7):
        # Filter data for this episode from first set of columns
        episode_mask = df['episode'] == episode_num
        episode_data = df[episode_mask].dropna()
        
        if len(episode_data) > 0:
            # Use only the first set of columns
            episode_clean = episode_data[['episode', 't', 'state', 'action', 'reward', 'next_state', 'next_action']].copy()
            episodes_data.append(episode_clean)
    
    # Process episodes from the second set of columns (with .1 suffix)
    for episode_num in range(1, 7):
        # Filter data for this episode from second set of columns
        episode_mask = df['episode.1'] == episode_num
        episode_data = df[episode_mask].dropna()
        
        if len(episode_data) > 0:
            # Use the second set of columns and rename them
            episode_clean = episode_data[['episode.1', 't.1', 'state.1', 'action.1', 'reward.1', 'next_state.1', 'next_action.1']].copy()
            episode_clean.columns = ['episode', 't', 'state', 'action', 'reward', 'next_state', 'next_action']
            episodes_data.append(episode_clean)
    
    # Define state and action spaces - include complete survival problem state space
    all_states = set()
    all_actions = set()
    
    for episode_data in episodes_data:
        all_states.update(episode_data['state'].unique())
        all_states.update(episode_data['next_state'].unique())
        all_actions.update(episode_data['action'].unique())
        all_actions.update(episode_data['next_action'].unique())
    
    # Complete survival problem state space (even if not all appear in data)
    complete_states = ["Full, Rested", "Full, Tired", "Hungry, Rested", "Hungry, Tired"]
    complete_actions = ["Hunt", "Rest"]
    
    # Use complete state space for proper Q-table initialization
    states = complete_states
    actions = complete_actions
    
    print("States found:", states)
    print("Actions found:", actions)
    print("Number of episodes:", len(episodes_data))
    
    # Initialize Q-table with initial Q-value
    Q = {}
    for state in states:
        Q[state] = {}
        for action in actions:
            Q[state][action] = initial_q_value
    
    print(f"Initial Q-values (all initialized to {initial_q_value}):")
    for state in states:
        for action in actions:
            print(f"Q({state}, {action}) = {Q[state][action]}")
    
    # SARSA Update: Q̂π(s,a) ← (1-η)Q̂π(s,a) + η[r + γQ̂π(s',a')]
    print(f"\nApplying SARSA updates with η={eta}, γ={gamma}:")
    print("Using equation: Q̂π(s,a) ← (1-η)Q̂π(s,a) + η[r + γQ̂π(s',a')]")
    
    update_count = 0
    for episode_idx, episode_data in enumerate(episodes_data, 1):
        print(f"\n--- Episode {episode_idx} ---")
        
        for _, row in episode_data.iterrows():
            state = row['state']
            action = row['action']
            reward = row['reward']
            next_state = row['next_state']
            next_action = row['next_action']
            
            # SARSA update using the equation: Q̂π(s,a) ← (1-η)Q̂π(s,a) + η[r + γQ̂π(s',a')]
            old_q = Q[state][action]
            data_term = reward + gamma * Q[next_state][next_action]
            new_q = (1 - eta) * old_q + eta * data_term
            Q[state][action] = new_q
            
            update_count += 1
            print(f"Step {update_count}: Q({state}, {action})")
            print(f"  Old Q̂π(s,a) = {old_q:.3f}")
            print(f"  Data term [r + γQ̂π(s',a')] = {reward} + {gamma} * {Q[next_state][next_action]:.3f} = {data_term:.3f}")
            print(f"  New Q̂π(s,a) = (1-{eta}) * {old_q:.3f} + {eta} * {data_term:.3f} = {new_q:.3f}")
    
    return Q, states, actions

def print_final_q_values(Q, states, actions):
    """Print the final Q-values in a formatted table."""
    print("\n" + "="*60)
    print("FINAL Q-VALUES")
    print("="*60)
    
    # Create a formatted table
    print(f"{'State':<20} {'Action':<10} {'Q-Value':<10}")
    print("-" * 40)
    
    for state in states:
        for action in actions:
            print(f"{state:<20} {action:<10} {Q[state][action]:.4f}")
    
    print("\nQ-Values by State:")
    for state in states:
        print(f"\n{state}:")
        for action in actions:
            print(f"  Q({state}, {action}) = {Q[state][action]:.4f}")

if __name__ == "__main__":
    # Run SARSA on the provided data
    csv_file = "data_4_SARSA_Q4.csv"
    
    print("SARSA Policy Evaluation")
    print("="*50)
    print("Initial assumption: All Q̂π(*, *) = 1")
    print("Parameters: η = 0.5, γ = 1.0")
    print("Using equation: Q̂π(s,a) ← (1-η)Q̂π(s,a) + η[r + γQ̂π(s',a')]")
    
    # Run SARSA algorithm
    Q_values, states, actions = sarsa_policy_evaluation(csv_file, eta=0.5, gamma=1.0, initial_q_value=1.0)
    
    # Print final results
    print_final_q_values(Q_values, states, actions)
