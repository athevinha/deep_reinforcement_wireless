"""
Environment Class for Wireless Communication Anti-Jamming Simulation
Implements the Markov Decision Process (MDP) environment
"""

from parameters import *
import numpy as np 
import random 
from scipy .stats import poisson 


class Environment :
    """
    Wireless communication environment with jammer interference.
    
    State Space: (jammer_state, data_state, energy_state)
    - jammer_state: 0 (idle) or 1 (active)
    - data_state: 0 to d_queue_size (packets in queue)
    - energy_state: 0 to e_queue_size (energy units available)
    """

    def __init__ (self ):
        self .jammer_state =0 
        self .data_state =0 
        self .energy_state =0 

    def reset (self ):
        """Reset environment to initial state"""
        self .jammer_state =0 
        self .data_state =0 
        self .energy_state =0 
        return self .get_state ()

    def get_state (self ):
        """
        Convert current state to state index for Q-learning.
        Returns integer state ID.
        """
        count =0 
        state =0 
        for jammer in range (0 ,2 ):
            for data in range (0 ,d_queue_size +1 ):
                for energy in range (0 ,e_queue_size +1 ):
                    if (self .jammer_state ==jammer and 
                    self .data_state ==data and 
                    self .energy_state ==energy ):
                        state =count 
                    count +=1 
        return state 

    def get_state_deep (self ):
        """
        Get state representation for Deep Q-Learning.
        Returns numpy array [jammer_state, data_state, energy_state]
        """
        return np .array ([self .jammer_state ,self .data_state ,self .energy_state ])

    def get_possible_action (self ):
        """
        Get list of valid actions in current state.
        
        Action Space:
        0: Stay idle
        1: Active transmit (requires jammer idle, data > 0, energy >= e_t)
        2: Harvest energy (requires jammer active)
        3: Backscatter (requires jammer active, data > 0)
        4-6: Rate adaptation at different rates (requires jammer active, energy >= e_t)
        """
        list_actions =[0 ]

        if (self .jammer_state ==0 and self .data_state >0 
        and self .energy_state >=e_t ):
            list_actions .append (1 )

        if self .jammer_state ==1 :
            list_actions .append (2 )
            if self .data_state >0 :
                list_actions .append (3 )
            if self .data_state >0 and self .energy_state >=e_t :
                list_actions .append (4 )
                list_actions .append (5 )
                list_actions .append (6 )

        return list_actions 

    def calculate_reward (self ,action ):
        """
        Calculate immediate reward for taking action in current state.
        Reward = number of successfully transmitted packets
        """
        reward =0 

        if action ==0 :
            reward =0 
        elif action ==1 :
            reward =self .active_transmit (d_t )
        elif action ==2 :
            energy_harvested =random .choices (e_hj_arr ,nu_p ,k =1 )[0 ]
            return energy_harvested 
        elif action ==3 :
            d_bj =random .choices (d_bj_arr ,nu_p ,k =1 )[0 ]
            max_rate =min (b_dagger ,self .data_state )
            reward =min (d_bj ,max_rate )
        elif action in [4 ,5 ,6 ]:
            ra_index =action -4 
            reward =self .active_transmit (dt_ra_arr [ra_index ])

        return reward 

    def active_transmit (self ,maximum_transmit_packets ):
        """
        Calculate number of packets that can be actively transmitted.
        Limited by available data, energy, and maximum rate.
        """
        num_transmitted =0 

        if self .data_state ==0 or self .energy_state <e_t :
            return 0 


        max_by_energy =self .energy_state //e_t 
        max_by_data =self .data_state 

        num_transmitted =min (maximum_transmit_packets ,max_by_data ,max_by_energy )

        return num_transmitted 

    def perform_action (self ,action ):
        """
        Execute action and update environment state.
        Returns: (reward, next_state_id)
        """
        reward =self .calculate_reward (action )


        if action ==1 :
            self .data_state -=reward 
            self .energy_state -=reward *e_t 
        elif action ==2 :
            self .energy_state =min (e_queue_size ,self .energy_state +reward )
            reward =0 
        elif action ==3 :
            self .data_state -=reward 
        elif action in [4 ,5 ,6 ]:
            self .data_state -=reward 
            self .energy_state -=reward *e_t 


        data_arrive =poisson .rvs (mu =arrival_rate ,size =1 )[0 ]
        self .data_state =min (d_queue_size ,self .data_state +data_arrive )


        if self .jammer_state ==0 :
            if np .random .random ()>nu :
                self .jammer_state =1 
        else :
            if np .random .random ()<=nu :
                self .jammer_state =0 

        next_state =self .get_state ()
        return reward ,next_state 

    def perform_action_deep (self ,action ):
        """
        Execute action for Deep Q-Learning.
        Returns: (reward, next_state_array)
        """
        reward =self .calculate_reward (action )


        if action ==1 :
            self .data_state -=reward 
            self .energy_state -=reward *e_t 
        elif action ==2 :
            self .energy_state =min (e_queue_size ,self .energy_state +reward )
            reward =0 
        elif action ==3 :
            self .data_state -=reward 
        elif action in [4 ,5 ,6 ]:
            self .data_state -=reward 
            self .energy_state -=reward *e_t 


        data_arrive =poisson .rvs (mu =arrival_rate ,size =1 )[0 ]
        self .data_state =min (d_queue_size ,self .data_state +data_arrive )


        if self .jammer_state ==0 :
            if np .random .random ()>nu :
                self .jammer_state =1 
        else :
            if np .random .random ()<=nu :
                self .jammer_state =0 

        next_state =self .get_state_deep ()
        return reward ,next_state 
