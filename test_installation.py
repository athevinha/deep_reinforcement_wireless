"""
Quick test script to verify installation and basic functionality
Run this after installation to ensure everything works correctly
"""

import sys 


def test_imports ():
    """Test if all required packages are installed"""
    print ("Testing package imports...")

    try :
        import numpy as np 
        print ("  ✓ NumPy imported successfully (version: {})".format (np .__version__ ))
    except ImportError :
        print ("  ✗ NumPy import failed")
        return False 

    try :
        import scipy 
        print ("  ✓ SciPy imported successfully (version: {})".format (scipy .__version__ ))
    except ImportError :
        print ("  ✗ SciPy import failed")
        return False 

    try :
        import tensorflow as tf 
        print ("  ✓ TensorFlow imported successfully (version: {})".format (tf .__version__ ))


        gpus =tf .config .list_physical_devices ('GPU')
        if gpus :
            print ("    → {} GPU(s) detected: {}".format (len (gpus ),[gpu .name for gpu in gpus ]))
        else :
            print ("    → No GPU detected (will use CPU)")
    except ImportError :
        print ("  ✗ TensorFlow import failed")
        return False 

    try :
        import keras 
        print ("  ✓ Keras imported successfully (version: {})".format (keras .__version__ ))
    except ImportError :
        print ("  ✗ Keras import failed")
        return False 

    try :
        import matplotlib 
        print ("  ✓ Matplotlib imported successfully (version: {})".format (matplotlib .__version__ ))
    except ImportError :
        print ("  ✗ Matplotlib import failed (optional, needed for visualization)")

    return True 


def test_environment ():
    """Test environment initialization"""
    print ("\nTesting environment...")

    try :
        from environment import Environment 
        from parameters import *

        env =Environment ()
        print ("  ✓ Environment created successfully")

        state =env .get_state ()
        print ("  ✓ Initial state: {}".format (state ))

        actions =env .get_possible_action ()
        print ("  ✓ Possible actions: {}".format (actions ))


        reward ,next_state =env .perform_action (0 )
        print ("  ✓ Action performed (reward: {}, next_state: {})".format (reward ,next_state ))

        return True 
    except Exception as e :
        print ("  ✗ Environment test failed: {}".format (e ))
        return False 


def test_q_learning ():
    """Test Q-learning agent initialization"""
    print ("\nTesting Q-learning agent...")

    try :
        from q_learning_agent import QLearningAgent 

        agent =QLearningAgent ()
        print ("  ✓ Q-learning agent created")
        print ("  ✓ Q-table shape: {}".format (agent .q_matrix .shape ))

        return True 
    except Exception as e :
        print ("  ✗ Q-learning test failed: {}".format (e ))
        return False 


def test_deep_q_learning ():
    """Test Deep Q-learning agent initialization"""
    print ("\nTesting Deep Q-learning agent...")

    try :
        from deep_q_learning_agent import DeepQLearningAgent 

        agent =DeepQLearningAgent ()
        print ("  ✓ Deep Q-learning agent created")


        import numpy as np 
        test_input =np .array ([[0 ,5 ,3 ]])
        output =agent .model .predict (test_input ,verbose =0 )
        print ("  ✓ Neural network forward pass successful")
        print ("  ✓ Output shape: {}".format (output .shape ))

        return True 
    except Exception as e :
        print ("  ✗ Deep Q-learning test failed: {}".format (e ))
        return False 


def run_quick_training ():
    """Run a very short training to ensure everything works"""
    print ("\nRunning quick training test (100 iterations)...")

    try :
        from q_learning_agent import QLearningAgent 
        from parameters import *


        original_T =T 
        T =100 

        agent =QLearningAgent ()
        epsilon =1.0 
        total_reward =0 

        for i in range (100 ):
            current_state =agent .env .get_state ()
            list_actions =agent .env .get_possible_action ()

            if np .random .random ()<=epsilon :
                action =np .random .choice (list_actions )
            else :
                action =list_actions [0 ]

            reward ,next_state =agent .env .perform_action (action )
            total_reward +=reward 

            epsilon *=0.99 

        avg_reward =total_reward /100 
        print ("  ✓ Training completed successfully")
        print ("  ✓ Average reward: {:.4f}".format (avg_reward ))

        return True 
    except Exception as e :
        print ("  ✗ Training test failed: {}".format (e ))
        return False 


def main ():
    """Run all tests"""
    print ("="*70 )
    print ("DEEP REINFORCEMENT LEARNING - INSTALLATION TEST")
    print ("="*70 )
    print ()

    results =[]


    results .append (("Package Imports",test_imports ()))
    results .append (("Environment",test_environment ()))
    results .append (("Q-Learning Agent",test_q_learning ()))
    results .append (("Deep Q-Learning Agent",test_deep_q_learning ()))
    results .append (("Quick Training",run_quick_training ()))


    print ("\n"+"="*70 )
    print ("TEST SUMMARY")
    print ("="*70 )

    passed =0 
    for test_name ,result in results :
        status ="PASSED ✓"if result else "FAILED ✗"
        print ("  {:<25} {}".format (test_name +":",status ))
        if result :
            passed +=1 

    print ("="*70 )
    print ("Total: {}/{} tests passed".format (passed ,len (results )))
    print ("="*70 )

    if passed ==len (results ):
        print ("\n🎉 All tests passed! Your environment is ready.")
        print ("\nNext steps:")
        print ("  1. Run Q-learning:       python q_learning_agent.py")
        print ("  2. Run Deep Q-learning:  python deep_q_learning_agent.py")
        print ("  3. Compare both:         python compare_agents.py")
    else :
        print ("\n⚠️  Some tests failed. Please check the error messages above.")
        print ("    Try reinstalling dependencies: pip install -r requirements.txt")

    return passed ==len (results )


if __name__ =="__main__":
    success =main ()
    sys .exit (0 if success else 1 )
