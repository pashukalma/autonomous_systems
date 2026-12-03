import numpy as np
import matplotlib.pyplot as plt
import random

DEBUG = False
DEFAULT_REWARD = -0.01 # Negative reward for each non-terminal step
JUNK_CMD_REWARD = -0.1 # Negative reward for invalid commands
QUEST_REWARD = 1 # positive reward for finishing quest
STEP_COUNT = 0  #count the number of steps in current episode
MAX_STEPS = 20

# --Simple quests (Robot Warehouse edition)
quests = ['Navigation offline.', 'Energy levels critical.', 'System diagnostics failing.', 'Battery depleted.']
quests_map = {}

quest_actions = ['calibrate', 'harvest', 'stabilize', 'rest'] # Aligned to: calibrate -> calibrate navigation, harvest -> pick pallet, stabilize -> reboot server, rest -> charge battery
quest_objects = ['steering', 'plants', 'core', 'crew'] 

rooms = ['Bridge', 'Greenhouse', 'Reactor', 'Habitation']

bridge_desc = [
    'This busy loading dock has views of incoming trucks, loading bays, and active conveyors.',
    'You have entered the loading dock area. You can calibrate steering controls on the guidance wheels here.',
    'This bay is filled with transport forklifts and flashing status screens.',
    'A high-tech docking station with interactive routing maps.'
]
greenhouse_desc = [
    'This massive inventory aisle has storage racks, plastic containers, and automated shelves.',
    'You have arrived at the inventory module. You can harvest plants or retrieve cargo items here.',
    'This storage aisle is warm and smells of wooden pallets and cardboard boxes.',
    'A vertical sorting rack hosting dynamic storage bins and heavy supply boxes.'
]
reactor_desc = [
    'This loud server corridor has cooling fans, electrical cables, and central system routers.',
    'You have entered the main control room. You can stabilize core server connections here.',
    'This power distribution room is highly secured and contains active electrical circuits.',
    'A glowing power distributor module pulsing with high voltage.'
]
habitation_desc = [
    'This quiet maintenance bay has docking pads, spare parts, and tool cabinets.',
    'You have reached the robot charging pad station. You can rest tired battery cells here.',
    'This central repair zone is meant for diagnostics and daily battery charging.',
    'A soft charging platform designed for automatic recharge cycles.'
]

rooms_desc = {'Bridge': bridge_desc, 'Greenhouse': greenhouse_desc, 'Reactor': reactor_desc, 'Habitation': habitation_desc}
rooms_desc_map = {}

actions = ['harvest', 'rest', 'calibrate', 'stabilize', 'go']
objects = ['plants', 'crew', 'steering', 'core', 'north', 'south', 'east', 'west']

bridge_valid_act = ['go', 'go', 'calibrate']
bridge_valid_obj = ['south', 'west', 'steering']
bridge_transit = ['Habitation', 'Greenhouse', 'Bridge']

greenhouse_valid_act = ['go', 'go', 'harvest']
greenhouse_valid_obj = ['south', 'east', 'plants']
greenhouse_transit = ['Reactor', 'Bridge', 'Greenhouse']

reactor_valid_act = ['go', 'go', 'stabilize']
reactor_valid_obj = ['north', 'east', 'core']
reactor_transit = ['Greenhouse', 'Habitation', 'Reactor']

habitation_valid_act = ['go', 'go', 'rest']
habitation_valid_obj = ['north', 'west', 'crew']
habitation_transit = ['Bridge', 'Reactor', 'Habitation']

rooms_valid_acts = {'Bridge': bridge_valid_act, 'Greenhouse': greenhouse_valid_act, 'Reactor': reactor_valid_act, 'Habitation': habitation_valid_act}
rooms_valid_objs = {'Bridge': bridge_valid_obj, 'Greenhouse': greenhouse_valid_obj, 'Reactor': reactor_valid_obj, 'Habitation': habitation_valid_obj}
rooms_transit = {'Bridge': bridge_transit, 'Greenhouse': greenhouse_transit, 'Reactor': reactor_transit, 'Habitation': habitation_transit}

NUM_ROOMS = len(rooms)
NUM_QUESTS = len(quests)
NUM_ACTIONS = len(actions)
NUM_OBJECTS = len(objects)

command_is_valid = np.zeros((NUM_ROOMS, NUM_ACTIONS, NUM_OBJECTS))
transit_matrix = np.zeros((NUM_ROOMS, NUM_ACTIONS, NUM_OBJECTS, NUM_ROOMS))

def text_to_hidden_state_mapping():
    for i in range(NUM_ROOMS):
        room_name = rooms[i]
        for room_desc in rooms_desc[room_name]:
            rooms_desc_map[room_desc] = i

    for i in range(NUM_QUESTS):
        quest_text = quests[i]
        quests_map[quest_text] = i

def load_game_data():
    for room_name in rooms_valid_acts:
        room_index = rooms.index(room_name)
        valid_acts = rooms_valid_acts[room_name]
        valid_objs = rooms_valid_objs[room_name]
        transit = rooms_transit[room_name]

        for valid_index, act in enumerate(valid_acts):
            obj = valid_objs[valid_index]
            act_index = actions.index(act)
            obj_index = objects.index(obj)
            command_is_valid[room_index, act_index, obj_index] = 1

            next_room_name = transit[valid_index]
            next_room_index = rooms.index(next_room_name)
            transit_matrix[room_index, act_index, obj_index, next_room_index] = 1

    text_to_hidden_state_mapping()

def step_game(current_room_desc, current_quest_desc, action_index, object_index):
    global STEP_COUNT
    STEP_COUNT = STEP_COUNT + 1
    terminal = (STEP_COUNT >= MAX_STEPS)

    current_room_index = rooms_desc_map[current_room_desc]
    quest_index = quests_map[current_quest_desc]

    if (command_is_valid[current_room_index, action_index, object_index] == 1):
        if ((actions[action_index] == quest_actions[quest_index]) and (objects[object_index] == quest_objects[quest_index])):
            terminal = True
            reward = QUEST_REWARD
        else:
            reward = DEFAULT_REWARD

        next_room_dist = transit_matrix[current_room_index, action_index, object_index, :]
        next_room_index = np.random.choice(NUM_ROOMS, p=next_room_dist)
        next_room_name = rooms[next_room_index]
        next_room_desc_index = np.random.randint(len(rooms_desc[next_room_name]))
        next_room_desc = rooms_desc[next_room_name][next_room_desc_index]
    else:
        reward = DEFAULT_REWARD + JUNK_CMD_REWARD
        next_room_desc = current_room_desc

    next_quest_desc = current_quest_desc
    return (next_room_desc, next_quest_desc, reward, terminal)

def newGame():
    global STEP_COUNT
    STEP_COUNT = 0
    room_index = np.random.randint(NUM_ROOMS)
    room_name = rooms[room_index]
    room_desc_index = np.random.randint(len(rooms_desc[room_name]))
    room_desc = rooms_desc[room_name][room_desc_index]

    quest_index = np.random.randint(len(quests))
    quest_desc = quests[quest_index]

    terminal = False
    return (room_desc, quest_desc, terminal)

def get_actions():
    return (actions)

def get_objects():
    return (objects)

def make_all_states_index():
    dictionary_room_desc = {}
    dictionary_quest_desc = {}
    for room in rooms_desc:
        for desc in rooms_desc[room]:
            if desc not in dictionary_room_desc:
                dictionary_room_desc[desc] = len(dictionary_room_desc)

    for quest in quests:
        if quest not in dictionary_quest_desc:
            dictionary_quest_desc[quest] = len(dictionary_quest_desc)

    return (dictionary_room_desc, dictionary_quest_desc)