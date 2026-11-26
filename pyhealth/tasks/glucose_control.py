from typing import List, Dict
from pyhealth.tasks.base_task import BaseTask
from pyhealth.data import Patient
import os

def rl4bg_root():
    from bgp.simglucose.envs import simglucose_gym_env
    rl4bg_simulator_dir = os.path.dirname(simglucose_gym_env.__file__)

    return os.path.abspath(os.path.join(rl4bg_simulator_dir, "..", "..", ".."))

class GlucoseControlTask(BaseTask):

    task_name = 'glucose_control'

    input_schema = {
                        "state": "tensor",
                        "action": "tensor",
                        "reward": "tensor",
                        "next_state": "tensor",
                        "done": "tensor",
                        "truncated": "tensor" 
                    }

    output_schema = {}

    def __init__(
                    self, 
                    root_dir=None,
                    duration_hrs = 24,
                    history_hrs = 4,
                    seed = 1,
                    reward_fun = None,
                    hist_init = True                    
                ):
        super().__init__()
        self.duration_hrs = duration_hrs
        self.history_hrs = history_hrs
        self.seed = seed
        self.root_dir = root_dir
        self.reward_fun = reward_fun
        self.hist_init = hist_init

    def __call__(self, patient: Patient) -> List[Dict]:

        from bgp.rl.reward_functions import magni_reward
        from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv
        from bgp.simglucose.controller.basal_bolus_ctrller import ManualBBController

        reward_fun = self.reward_fun
        root_dir = self.root_dir

        if reward_fun is None:
            reward_fun = magni_reward

        if root_dir is None:
            root_dir = rl4bg_root()

        samples = []

        patient_name = patient.patient_id
        events_simglucose = patient.get_events(event_type="simglucose")[0]
        events_quest2 = patient.get_events(event_type="quest2")[0]
        events_pid_params = patient.get_events(event_type="pid_params")[0]

        # Extract physiological parameters
        bw = float(events_simglucose.attr_dict["bw"])
        u2ss = float(events_simglucose.attr_dict["u2ss"])

        # Extract controller parameters
        cr = float(events_quest2.attr_dict["cr"])
        cf = float(events_quest2.attr_dict["cf"])

        # Calculate basal insulin rate
        basal = u2ss * bw / 6000

        """
        print("Patient:", patient_name)
        print("Body weight:", bw)
        print("u2ss:", u2ss)
        print("CR:", cr)
        print("CF:", cf)
        print("Basal:", basal)
        """


 

        # Create simulator
        env = DeepSACT1DEnv(
            
                            reward_fun=reward_fun,
                            #reward_fun=risk_diff,
                            patient_name=patient_name,

                            seeds={
                                "numpy": self.seed,
                                "sensor": self.seed,
                                "scenario": self.seed,
                            },

                            reset_lim={
                                "lower_lim": 10,
                                "upper_lim": 1000,
                            },

                            bw_meals=True,
                            n_hours=self.history_hrs,

                            action_scale=1,
                            action_cap=None,

                            #hist_init=False,
                            hist_init=self.hist_init,
                            harrison_benedict=True,
                            meal_duration=5,

                            source_dir=root_dir,
                        )

        # Get sample time (simulator advances by this amount of time for each step)
        sample_time = env.sample_time

        initial_state = env.get_state()

        #print("Sample time:", sample_time)
        #print("Initial state shape:", initial_state.shape)
        #print("Initial state:", initial_state)


        # Create controller
        controller = ManualBBController(
            target=140,
            cr=cr,
            cf=cf,
            basal=basal,
            sample_rate=sample_time,
            use_cf=True,
            use_bol=True,
            cooldown=180,
            corrected=True,
            use_low_lim=True,
            low_lim=140
        )

        # Run simulation loop
        steps = int(self.duration_hrs*60/sample_time) # sample time is in minutes
        state = env.get_state()
        action = controller.manual_bb_policy(carbs=0, glucose=140)

        for i in range(steps):
            step_insulin_action = action.basal + action.bolus
            next_state, reward, done, info = env.step(action=step_insulin_action)

            if i == steps-1 and done == False:
                truncated = True
            else:
                truncated = False

            #Update samples
            samples.append(
                {
                    "patient_id": patient_name,
                    "step": i,
                    "state": state.tolist(),
                    "action": [float(step_insulin_action)],
                    "reward": [float(reward)],
                    "next_state": next_state.tolist(),
                    "done": [float(done)],
                    "truncated": [float(truncated)] 
                }
            )

            if done:
                print("Simulation terminated at step:", i)
                break

            # Get glucose and carb info for next action
            glucose = env.env.CGM_hist[-1]
            carbs = info["meal"] * sample_time

            action = controller.manual_bb_policy(carbs=carbs, glucose=glucose)

            state = next_state


        return samples





if __name__ == "__main__":

    #from pyhealth_dev.datasets.simglucose_data import SimGlucoseDataset
    from pyhealth.datasets import SimGlucoseDataset

    root_dir = rl4bg_root()
    data_dir = os.path.join(root_dir, "bgp", "simglucose", "params")

    dataset = SimGlucoseDataset(root=data_dir)

    task = GlucoseControlTask(
        duration_hrs=24, 
        history_hrs=4, 
        seed=1,
        reward_fun=None,
        hist_init=True
    )

   
    """
    #Tests
    print("Number of samples:", len(samples))
    print("Sample keys:", samples[0].keys())
    print("State length:", len(samples[0]["state"]))
    print("Next state length:", len(samples[0]["next_state"]))
    print("First action:", samples[0]["action"])
    print("First reward:", samples[0]["reward"])
    print("Last truncation:", samples[-1]["truncated"])

    assert len(samples) == 288

    for i in range(len(samples) - 1):
        assert samples[i]["next_state"] == samples[i+1]["state"]

    assert samples[-1]["done"] == [0.0]
    assert samples[-1]["truncated"] == [1.0]

    print("All transition checks passed")
    """

    sample_dataset = dataset.set_task(task, num_workers=1)

    print("Number of samples:", len(sample_dataset))
    print("Sample keys:", sample_dataset[0].keys())

    print("State shape:", sample_dataset[0]["state"].shape)
    print("Action shape:", sample_dataset[0]["action"].shape)
    print("Reward shape:", sample_dataset[0]["reward"].shape)
    print("Next state shape:", sample_dataset[0]["next_state"].shape)

    print("First sample:", sample_dataset[0])





