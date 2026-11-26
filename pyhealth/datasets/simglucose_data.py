from pathlib import Path
from pyhealth.datasets import BaseDataset

class SimGlucoseDataset(BaseDataset):
    """Dataset class for the Simglucose dataset.
    Attributes:
        root (str): Root directory of the raw data.
        dataset_name (str): Name of the dataset.
        config_path (str): Path to the configuration file.
    """
    def __init__(
            self, 
            root: str = "./data/simglucose", 
            dataset_name: str = "simglucose", 
            config_path: str | Path | None = None,
            **kwargs,        
    ):
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "simglucose.yaml"

        super().__init__(
            root=root,
            tables = ['simglucose', 'quest2', 'pid_params'], 
            dataset_name=dataset_name, 
            config_path=config_path,
            **kwargs,
        )




if __name__ == "__main__":
    dataset = SimGlucoseDataset()
    dataset.stats()

    patient = dataset.get_patient("adult#001")
    events_simglucose = patient.get_events(event_type="simglucose")[0]
    events_quest2 = patient.get_events(event_type="quest2")[0]
    events_pid_params = patient.get_events(event_type="pid_params")[0]

    
    print("Number of simglucose attributes:", len(events_simglucose.attr_dict))
    print("Number of quest2 attributes:", len(events_quest2.attr_dict))
    print("Number of pid_params attributes:", len(events_pid_params.attr_dict))


    
    """
    print("Patient:", patient.patient_id)
    print("Number of events:", len(events))
    print("Body weight:", events[0]["bw"])
    print("Basal glucose:", events[0]["gb"])
    print("Basal insulin:", events[0]["ib"])
    print("Basal glucose production:", events[0]["egpb"])
    """