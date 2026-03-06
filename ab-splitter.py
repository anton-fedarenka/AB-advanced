import numpy as np
import hashlib


class ABSplitter:
    """
    The class implements the distribution of experiments across slots and determines the user's configuration 
    (which experiments the user participates in and which group in each experiment the user is in: 
    the pilot or the control group).

    :count_slots: number of slots
    :salt_one: salt for calculating the hash to divide users into slots.
    :salt_two: salt for calculating the hash for splitting into pilot and control groups.
    
    :slots: array of slot ids
    :experiments: list of dictionaries describing experiments
    :experiment_to_slots: dictionary {experiment_id: [slot, ...]}
    :slot_to_experiments: dictionary {slot: [experiment_id, ...]}
    """
    def __init__(self, count_slots, salt_one, salt_two):
        self.count_slots = count_slots 
        self.salt_one = salt_one
        self.salt_two = salt_two

        self.slots = np.arange(count_slots)
        self.experiments = []
        self.experiment_to_slots = dict()
        self.slot_to_experiments = dict()


    def _get_hash_modulo(self, value, modulo, salt):
        """Calculating (hash(value) + salt) % modulo."""
        hash_value = int(hashlib.md5(str.encode(str(value) + str(salt))).hexdigest(), 16)
        return hash_value % modulo


    def split_experiments(self, experiments):
        """
        Sets up multiple experiments and distributes them across slots.

        Нужно определить атрибуты класса:
        Class attributes to determine
            self.experiments - list of dictionaries with experiments
            self.experiment_to_slots - dictionary {experiment_id: [slot, ...]}
            self.slot_to_experiments - dictionary {slot: [experiment_id, ...]}
        experiments - list of dicts describing experiments. Dictionaries contain 3 keys:
            experiment_id - experiment id,
            count_slots - number of slots required,
            conflict_experiments - list, ids of incompatible (conflicting) experiments.
            Example: {'experiment_id': 'exp_16', 'count_slots': 3, 'conflict_experiments': ['exp_13']}
        return: List[dict], list of experiments, that cannot be placed in slots. 
                Returns an empty list if all experiments have enough slots.
        """
        self.experiments = experiments
        pilots = sorted(experiments, key = lambda x: len(x['conflict_experiments']), reverse=True)
        
        self.experiment_to_slots = {exp['experiment_id']: [] for exp in self.experiments}
        self.slot_to_experiments = {slot_id: [] for slot_id in self.slots}

        pilots_without_slots = []

        for pilot in pilots:
            if pilot['count_slots'] > self.count_slots:
                #print(f'ERROR: pilot_id={pilot["pilot_id"]} needs too many slots.')
                pilots_without_slots.append(pilot)
                continue
    
            # find available slots
            notavailable_slots = []
            for conflict_pilot_id in pilot['conflict_experiments']:
                notavailable_slots += self.experiment_to_slots[conflict_pilot_id]
            available_slots = list(set(self.slots) - set(notavailable_slots))
            
            if pilot['count_slots'] > len(available_slots):
                pilots_without_slots.append(pilot)
                continue
    
            # shuffle is needed to introduce randomness, otherwise they will all be ordered by slot number
            np.random.shuffle(available_slots)
            available_slots_orderby_count_pilot = sorted(
                available_slots,
                key=lambda x: len(self.slot_to_experiments[x]), reverse=True
            )
            pilot_slots = available_slots_orderby_count_pilot[:pilot['count_slots']]
            self.experiment_to_slots[pilot['experiment_id']] = pilot_slots
            for slot in pilot_slots:
                self.slot_to_experiments[slot].append(pilot['experiment_id'])
                
        return pilots_without_slots

        

    def process_user(self, user_id: str):
        """
        The function determines which experiments the user is assigned to.

        First, a user slot is determined. 
        Then, for each experiment in this slot, a pilot or control group is selected.

        user_id - user id.

        return - (int, List[tuple]), slot and list of pairs (experiment_id, pilot/control group).
            Example: (2, [('exp 3', 'pilot'), ('exp 5', 'control')]).
        """
        slot_id = self._get_hash_modulo(value = user_id, modulo = self.count_slots, salt = self.salt_one)

        if len(self.slot_to_experiments) == 0:
            raise 
            
        exp_groups = []
        for exp_id in self.slot_to_experiments[slot_id]: 
            ab_group = self._get_hash_modulo(value = user_id + str(exp_id), modulo=2, salt=self.salt_two)
            exp_groups.append((exp_id, 'pilot' if ab_group == 1 else 'control'))

        return (slot_id, exp_groups)
        