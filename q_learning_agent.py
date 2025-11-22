"""
Q-Learning Agent for Anti-Jamming Optimization
Implements tabular Q-learning with epsilon-greedy exploration
"""

from environment import Environment 
import numpy as np 
from parameters import *
import pickle 
import os 


class QLearningAgent :
    """
    Tabular Q-Learning agent for wireless anti-jamming.
    Maintains Q-table with dimensions (num_states x num_actions).
    """

    def __init__ (self ):
        self .env =Environment ()
        self .q_matrix =np .zeros ((num_states ,num_actions ))

    def save_q_table (self ,filename ='q_table.pkl'):
        """Save Q-table to file"""
        with open (filename ,'wb')as f :
            pickle .dump (self .q_matrix ,f )
        print (f"Q-table saved to {filename }")

    def load_q_table (self ,filename ='q_table.pkl'):
        """Load Q-table from file"""
        if os .path .exists (filename ):
            with open (filename ,'rb')as f :
                self .q_matrix =pickle .load (f )
            print (f"Q-table loaded from {filename }")
            return True 
        return False 

    def select_action (self ,current_state ,list_possible_actions ,epsilon ):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            current_state: Current state index
            list_possible_actions: List of valid actions
            epsilon: Exploration probability
        
        Returns:
            Selected action
        """
        if np .random .random ()<=epsilon :

            action =np .random .choice (list_possible_actions )
        else :

            max_q =-float ("inf")
            action =list_possible_actions [0 ]
            for action_t in list_possible_actions :
                if self .q_matrix [current_state ][action_t ]>max_q :
                    max_q =self .q_matrix [current_state ][action_t ]
                    action =action_t 
        return action 

    def learning (self ,verbose =True ):
        """
        Train Q-learning agent.
        
        Args:
            verbose: Whether to print progress
        """
        epsilon =1.0 
        decay =0.9999 
        min_epsilon =0.01 
        total_reward =0 


        self .env .reset ()

        print ("Starting Q-Learning Training...")
        print (f"Total iterations: {T }")
        print (f"Learning rate: {learning_rate_Q }")
        print (f"Discount factor: {gamma_Q }")
        print (f"Initial epsilon: {epsilon }, Min epsilon: {min_epsilon }, Decay: {decay }")
        print ("-"*60 )

        for i in range (T ):
            current_state =self .env .get_state ()
            list_possible_actions =self .env .get_possible_action ()


            action =self .select_action (current_state ,list_possible_actions ,epsilon )


            reward ,next_state =self .env .perform_action (action )
            total_reward +=reward 


            list_possible_next_actions =self .env .get_possible_action ()
            max_q =-float ("inf")
            for action_n in list_possible_next_actions :
                if self .q_matrix [next_state ][action_n ]>=max_q :
                    max_q =self .q_matrix [next_state ][action_n ]


            self .q_matrix [current_state ][action ]=(
            (1 -learning_rate_Q )*self .q_matrix [current_state ][action ]+
            learning_rate_Q *(reward +gamma_Q *max_q )
            )


            epsilon =max (min_epsilon ,epsilon *decay )


            if verbose and (i +1 )%step ==0 :
                avg_reward =total_reward /(i +1 )
                print (f"Iteration {i +1 :>7} | Avg Reward: {avg_reward :.4f} | Epsilon: {epsilon :.4f}")

        print ("-"*60 )
        print (f"Training completed! Final average reward: {total_reward /T :.4f}")

        return total_reward /T 

    def evaluate (self ,num_episodes =1000 ):
        """
        Evaluate learned policy without exploration.
        
        Args:
            num_episodes: Number of episodes to evaluate
        
        Returns:
            Average reward per episode
        """
        total_reward =0 
        self .env .reset ()

        for i in range (num_episodes ):
            current_state =self .env .get_state ()
            list_possible_actions =self .env .get_possible_action ()


            action =self .select_action (current_state ,list_possible_actions ,epsilon =0 )


            reward ,next_state =self .env .perform_action (action )
            total_reward +=reward 

        avg_reward =total_reward /num_episodes 
        print (f"Evaluation over {num_episodes } episodes: Avg Reward = {avg_reward :.4f}")
        return avg_reward 


def main ():
    """Main training function"""
    agent =QLearningAgent ()


    avg_reward =agent .learning (verbose =True )


    agent .save_q_table ('q_table.pkl')


    print ("\nEvaluating learned policy...")
    agent .evaluate (num_episodes =10000 )


if __name__ =="__main__":
    main ()
