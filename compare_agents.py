"""
Compare Q-Learning and Deep Q-Learning agents
Visualize training progress and performance
"""

import numpy as np 
import matplotlib .pyplot as plt 
from q_learning_agent import QLearningAgent 
from deep_q_learning_agent import DeepQLearningAgent 
from parameters import *


def train_and_compare (q_iterations =100000 ,dqn_iterations =100000 ,step_size =1000 ):
    """
    Train both agents and compare their performance.
    
    Args:
        q_iterations: Number of iterations for Q-learning
        dqn_iterations: Number of iterations for Deep Q-learning
        step_size: Record performance every N steps
    """
    print ("="*70 )
    print ("COMPARING Q-LEARNING vs DEEP Q-LEARNING")
    print ("="*70 )


    print ("\n[1/2] Training Q-Learning Agent...")
    q_agent =QLearningAgent ()
    q_rewards =[]
    q_total_reward =0 

    for i in range (q_iterations ):
        current_state =q_agent .env .get_state ()
        list_actions =q_agent .env .get_possible_action ()

        epsilon =max (0.01 ,1.0 *(0.9999 **i ))
        action =q_agent .select_action (current_state ,list_actions ,epsilon )

        reward ,next_state =q_agent .env .perform_action (action )
        q_total_reward +=reward 


        list_next_actions =q_agent .env .get_possible_action ()
        max_q =max ([q_agent .q_matrix [next_state ][a ]for a in list_next_actions ])
        q_agent .q_matrix [current_state ][action ]=(
        (1 -learning_rate_Q )*q_agent .q_matrix [current_state ][action ]+
        learning_rate_Q *(reward +gamma_Q *max_q )
        )

        if (i +1 )%step_size ==0 :
            avg_reward =q_total_reward /(i +1 )
            q_rewards .append (avg_reward )
            print (f"  Q-Learning: Iteration {i +1 }/{q_iterations } | Avg Reward: {avg_reward :.4f}")

    print (f"Q-Learning final average reward: {q_total_reward /q_iterations :.4f}")


    print ("\n[2/2] Training Deep Q-Learning Agent...")
    dqn_agent =DeepQLearningAgent ()
    dqn_rewards =[]
    dqn_total_reward =0 

    for i in range (dqn_iterations ):
        current_state =dqn_agent .env .get_state_deep ()
        current_state =np .reshape (current_state ,(1 ,num_features ))

        action =dqn_agent .get_action (current_state )
        reward ,next_state =dqn_agent .env .perform_action_deep (action )
        next_state =np .reshape (next_state ,(1 ,num_features ))

        dqn_total_reward +=reward 
        dqn_agent .remember (current_state ,action ,reward ,next_state )
        dqn_agent .replay ()

        if (i +1 )%update_target_network ==0 :
            dqn_agent .target_update ()

        if (i +1 )%step_size ==0 :
            avg_reward =dqn_total_reward /(i +1 )
            dqn_rewards .append (avg_reward )
            print (f"  Deep Q-Learning: Iteration {i +1 }/{dqn_iterations } | Avg Reward: {avg_reward :.4f}")

    print (f"Deep Q-Learning final average reward: {dqn_total_reward /dqn_iterations :.4f}")


    print ("\nGenerating comparison plot...")
    plot_comparison (q_rewards ,dqn_rewards ,step_size )


    q_agent .save_q_table ('q_table_comparison.pkl')
    dqn_agent .save_model ('dqn_model_comparison.keras')

    print ("\n"+"="*70 )
    print ("COMPARISON COMPLETE")
    print ("="*70 )
    print (f"Q-Learning Final Reward:      {q_total_reward /q_iterations :.4f}")
    print (f"Deep Q-Learning Final Reward: {dqn_total_reward /dqn_iterations :.4f}")
    improvement =((dqn_total_reward /dqn_iterations )-(q_total_reward /q_iterations ))/(q_total_reward /q_iterations )*100 
    print (f"Improvement:                  {improvement :+.2f}%")
    print ("="*70 )


def plot_comparison (q_rewards ,dqn_rewards ,step_size ):
    """
    Plot learning curves for both agents.
    
    Args:
        q_rewards: List of Q-learning rewards
        dqn_rewards: List of Deep Q-learning rewards
        step_size: Step size used for recording
    """
    plt .figure (figsize =(12 ,6 ))


    q_iterations =np .arange (1 ,len (q_rewards )+1 )*step_size 
    dqn_iterations =np .arange (1 ,len (dqn_rewards )+1 )*step_size 


    plt .plot (q_iterations ,q_rewards ,label ='Q-Learning',linewidth =2 ,color ='blue',alpha =0.7 )
    plt .plot (dqn_iterations ,dqn_rewards ,label ='Deep Q-Learning',linewidth =2 ,color ='red',alpha =0.7 )

    plt .xlabel ('Training Iterations',fontsize =12 )
    plt .ylabel ('Average Reward (Throughput)',fontsize =12 )
    plt .title ('Q-Learning vs Deep Q-Learning: Training Comparison',fontsize =14 ,fontweight ='bold')
    plt .legend (fontsize =11 )
    plt .grid (True ,alpha =0.3 )
    plt .tight_layout ()


    plt .savefig ('training_comparison.png',dpi =300 ,bbox_inches ='tight')
    print ("Plot saved as 'training_comparison.png'")

    plt .show ()


if __name__ =="__main__":

    train_and_compare (q_iterations =50000 ,dqn_iterations =50000 ,step_size =500 )
