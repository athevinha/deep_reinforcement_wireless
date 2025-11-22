"""
Deep Q-Learning Agent for Anti-Jamming Optimization
Implements DQN with experience replay and target network
"""

from environment import Environment 
import numpy as np 
from parameters import *
import tensorflow as tf 
from tensorflow import keras 
from keras .layers import Dense ,Input 
from keras .models import Model 
import os 


class DeepQLearningAgent :
    """
    Deep Q-Network (DQN) agent with experience replay and target network.
    Uses neural network to approximate Q-function.
    """

    def __init__ (self ):
        self .env =Environment ()


        self .state_history =[]
        self .action_history =[]
        self .reward_history =[]
        self .next_state_history =[]


        self .model =self .create_model ()
        self .target_model =self .create_model ()
        self .target_model .set_weights (self .model .get_weights ())


        self .epsilon =1.0 
        self .epsilon_min =0.01 
        self .epsilon_decay =0.9999 


        self .loss_function =keras .losses .Huber ()
        self .optimizer =keras .optimizers .Adam (learning_rate =learning_rate_deepQ )

    def create_model (self ):
        """
        Create neural network for Q-function approximation.
        
        Architecture:
        - Input: [jammer_state, data_state, energy_state]
        - Hidden layers: 512 -> 256 -> 64 (tanh activation)
        - Output: Q-values for each action (linear activation)
        """
        input_shape =(num_features ,)
        X_input =Input (input_shape )


        X =Dense (512 ,activation ="tanh")(X_input )
        X =Dense (256 ,activation ="tanh")(X )
        X =Dense (64 ,activation ="tanh")(X )


        X =Dense (num_actions ,activation ="linear")(X )

        model =Model (inputs =X_input ,outputs =X )
        return model 

    def remember (self ,state ,action ,reward ,next_state ):
        """
        Store experience in replay buffer.
        Implements circular buffer with maximum size.
        """
        self .state_history .append (state )
        self .action_history .append (action )
        self .reward_history .append (reward )
        self .next_state_history .append (next_state )


        if len (self .reward_history )>memory_size :
            del self .state_history [:1 ]
            del self .action_history [:1 ]
            del self .next_state_history [:1 ]
            del self .reward_history [:1 ]

    def replay (self ):
        """
        Train network on random mini-batch from experience replay buffer.
        Implements standard DQN update with target network.
        """
        if len (self .state_history )<batch_size :
            return 


        indices =np .random .choice (range (len (self .state_history )),size =batch_size )

        state_sample =np .array ([self .state_history [i ]for i in indices ]).reshape (
        (batch_size ,num_features ))
        action_sample =np .array ([self .action_history [i ]for i in indices ])
        reward_sample =np .array ([self .reward_history [i ]for i in indices ])
        next_state_sample =np .array ([self .next_state_history [i ]for i in indices ]).reshape (
        (batch_size ,num_features ))


        future_rewards =self .target_model .predict (next_state_sample ,verbose =0 )
        updated_q_values =reward_sample +gamma_deepQ *tf .reduce_max (future_rewards ,axis =1 )


        mask =tf .one_hot (action_sample ,num_actions )


        with tf .GradientTape ()as tape :
            q_values =self .model (state_sample ,training =True )
            q_action =tf .reduce_sum (tf .multiply (q_values ,mask ),axis =1 )
            loss =self .loss_function (updated_q_values ,q_action )

        grads =tape .gradient (loss ,self .model .trainable_variables )
        self .optimizer .apply_gradients (zip (grads ,self .model .trainable_variables ))

    def target_update (self ):
        """Update target network with weights from main network"""
        self .target_model .set_weights (self .model .get_weights ())

    def get_action (self ,state ):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state array [jammer, data, energy]
        
        Returns:
            Selected action
        """

        self .epsilon *=self .epsilon_decay 
        self .epsilon =max (self .epsilon_min ,self .epsilon )

        list_actions =self .env .get_possible_action ()

        if np .random .random ()<self .epsilon :

            return np .random .choice (list_actions )
        else :

            q_values =self .model .predict (state ,verbose =0 )[0 ]
            max_q =-float ("inf")
            action =list_actions [0 ]

            for action_t in list_actions :
                if q_values [action_t ]>=max_q :
                    max_q =q_values [action_t ]
                    action =action_t 
            return action 

    def learning (self ,verbose =True ):
        """
        Train Deep Q-Learning agent.
        
        Args:
            verbose: Whether to print progress
        """
        total_reward =0 


        self .env .reset ()

        print ("Starting Deep Q-Learning Training...")
        print (f"Total iterations: {T }")
        print (f"Learning rate: {learning_rate_deepQ }")
        print (f"Discount factor: {gamma_deepQ }")
        print (f"Batch size: {batch_size }")
        print (f"Memory size: {memory_size }")
        print (f"Target network update frequency: {update_target_network }")
        print ("-"*60 )

        for i in range (T ):

            current_state =self .env .get_state_deep ()
            current_state =np .reshape (current_state ,(1 ,num_features ))


            action =self .get_action (current_state )
            reward ,next_state =self .env .perform_action_deep (action )
            next_state =np .reshape (next_state ,(1 ,num_features ))

            total_reward +=reward 


            self .remember (current_state ,action ,reward ,next_state )


            self .replay ()


            if (i +1 )%update_target_network ==0 :
                self .target_update ()
                if verbose :
                    print (f"  -> Target network updated at iteration {i +1 }")


            if verbose and (i +1 )%step ==0 :
                avg_reward =total_reward /(i +1 )
                print (f"Iteration {i +1 :>7} | Avg Reward: {avg_reward :.4f} | Epsilon: {self .epsilon :.4f}")

        print ("-"*60 )
        print (f"Training completed! Final average reward: {total_reward /T :.4f}")

        return total_reward /T 

    def save_model (self ,filename ='dqn_model'):
        """Save trained model"""
        self .model .save (filename )
        print (f"Model saved to {filename }")

    def load_model (self ,filename ='dqn_model'):
        """Load trained model"""
        if os .path .exists (filename ):
            self .model =keras .models .load_model (filename )
            self .target_model =keras .models .load_model (filename )
            print (f"Model loaded from {filename }")
            return True 
        return False 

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
        self .epsilon =0 

        for i in range (num_episodes ):
            current_state =self .env .get_state_deep ()
            current_state =np .reshape (current_state ,(1 ,num_features ))


            action =self .get_action (current_state )


            reward ,next_state =self .env .perform_action_deep (action )
            total_reward +=reward 

        avg_reward =total_reward /num_episodes 
        print (f"Evaluation over {num_episodes } episodes: Avg Reward = {avg_reward :.4f}")
        return avg_reward 


def main ():
    """Main training function"""
    agent =DeepQLearningAgent ()


    avg_reward =agent .learning (verbose =True )


    agent .save_model ('dqn_model.keras')


    print ("\nEvaluating learned policy...")
    agent .evaluate (num_episodes =10000 )


if __name__ =="__main__":
    main ()
