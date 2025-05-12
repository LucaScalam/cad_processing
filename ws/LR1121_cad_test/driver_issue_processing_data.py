import numpy as np
import matplotlib.pyplot as plt
import csv
from datetime import datetime
import seaborn as sns

### Params to configure by the user
_TEST_ID = '02'
_NODES_ID = [0, 1, 2]
_PATH_TEMPLATE = 'data/rf_switch_test/test{}/{}.log'
_LOW_LIMIT_PKT_ID = 0
_HIGH_LIMIT_PKT_ID = 5000


### Data required by the script
_TX_MSG_TYPES = ['CADTestBcnTx', 'CADTestDataTx']
_RX_DETECTION_MSG_TYPES = ['CADTestBcnRx', 'CADTestDataRx']
_CAD_MSG_TYPES = ['CADTestCadDetection']

def read_rx_csv_file(file_name, path_template, node_id, low_limit_pkt_id, high_limit_pkt_id):
    """
    Method to read a csv file corresponding to the test with id `TEST_ID`. The results
    are returned in a container containing data following the shape:
    
            {
                'node_id': node_id,
                'msg_type': msg_type,
                'time': np.array(time_data),
                'source_id': np.array(source_id),
                'sf': np.array(sf),
                'bw': np.array(bw),
                'pkt_id': np.array(pkt_id),
                'tx_power': np.array(tx_power),
                'rssi': np.array(rssi),
                'snr': np.array(snr),
                'raw_snr': np.array(raw_snr),
                'cad_detection': np.array(cad_detection),
            }

    """
    all_types_together = _TX_MSG_TYPES + _RX_DETECTION_MSG_TYPES + _CAD_MSG_TYPES
    all_data = []

    for i in range(len(all_types_together)):
        msg_type = all_types_together[i]
        try:
            with open(path_template.format(_TEST_ID, file_name), 'r') as f:
                csvreader = csv.reader(f, delimiter=';')
                header = next(csvreader)

                time_data = []
                source_id = []
                sf = []
                bw = []
                pkt_id = []
                tx_power = []
                rssi = []
                snr = []
                raw_snr = []
                cad_detection = []

                for row in csvreader:
                    if len(row) <= 1:
                        continue ## skip rows with useless data
                    for row_element_id in range(len(row)):
                        fields_row_element = row[row_element_id].split(": ")
                        if (' ' + msg_type) in fields_row_element[0]:
                            time_data.append(int(row[row_element_id+1].split(": ")[1].split()[0]))
                            source_id.append(int(row[row_element_id+2].split(": ")[1]))
                            sf.append(int(row[row_element_id+3].split(": ")[1]))
                            bw.append(int(row[row_element_id+4].split(": ")[1]))
                            pkt_id.append(int(row[row_element_id+5].split(": ")[1]))
                            tx_power.append(int(row[row_element_id+6].split(": ")[1]))
                            if msg_type in _RX_DETECTION_MSG_TYPES:
                                rssi.append(int(row[row_element_id+7].split(": ")[1]))
                                snr.append(int(row[row_element_id+8].split(": ")[1]))
                                raw_snr.append(int(row[row_element_id+9].split(": ")[1]))
                            elif msg_type in _CAD_MSG_TYPES:
                                cad_detection.append(int(row[row_element_id+7].split(": ")[1]))
                                

            assert (len(pkt_id) == len(time_data)), "Pkts-ids and Time collected have different sizes"

            data_container_per_type = {
                'node_id': node_id,
                'msg_type': msg_type,
                'time': np.array(time_data),
                'source_id': np.array(source_id),
                'sf': np.array(sf),
                'bw': np.array(bw),
                'pkt_id': np.array(pkt_id),
                'tx_power': np.array(tx_power),
                'rssi': np.array(rssi),
                'snr': np.array(snr),
                'raw_snr': np.array(raw_snr),
                'cad_detection': np.array(cad_detection),
            }
            if len(data_container_per_type['pkt_id']) != 0:
                data_container_per_type = reduce_data_container_per_type(data_container_per_type, low_limit_pkt_id, high_limit_pkt_id)
            all_data.append(data_container_per_type)

        except FileNotFoundError:
            print(f"File not found: {file_name}, skipping...")
            return []

    return all_data

def find_closest_index(arr, target):
    """
    Finds the index of the closest value in the array to target
    """
    closest_index = np.abs(arr - target).argmin()
    return closest_index

def reduce_data_container_per_type(data_container_per_type, low_limit_pkt_id, high_limit_pkt_id):
    """
    Trims all fields in the data container up to the index corresponding to the closest pkt_id to `limit_pkt_id`.
    """
    start_idx = find_closest_index(data_container_per_type['pkt_id'], low_limit_pkt_id)
    end_idx = find_closest_index(data_container_per_type['pkt_id'], high_limit_pkt_id)

    for key in data_container_per_type:
        if isinstance(data_container_per_type[key], (list, np.ndarray)):
            data_container_per_type[key] = data_container_per_type[key][start_idx:end_idx]

    return data_container_per_type



def show_rssi_snr(rssi_collection, snr_collection, x_axis_collection):
    """
    Plot the distributions and time-series of the SNR and RSSI of the experiment results.
    """
    COLORS = ['#EE7733', '#0077BB', '#33BBEE', '#EE3377', '#CC3311', '#009988', '#BBBBBB']

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))  # 2 rows, 2 columns
    label_test = ['Actual RF Switch config', 'Fixed RF Switch config']
    # --- ROW 1, COL 1: RSSI over time ---
    for node_idx in range(len(rssi_collection)):
        y_rssi_axis = rssi_collection[node_idx][0]
        x_axis = x_axis_collection[node_idx][0]
        axs[0, 0].scatter(x_axis, y_rssi_axis, color=COLORS[node_idx], label=f'{label_test[node_idx]}', alpha=0.5)
    print(f'x_axis: {len(x_axis)}')
    print(f'y_axis: {len(y_rssi_axis)}')
    axs[0, 0].set_title("RSSI over Time")
    axs[0, 0].set_xlabel("# Iteration")
    axs[0, 0].set_ylabel("RSSI (dBm)")
    axs[0, 0].legend()
    axs[0, 0].grid(True)

    # --- ROW 1, COL 2: RSSI Histogram ---
    for node_idx in range(len(rssi_collection)):
        axs[0, 1].hist(rssi_collection[node_idx][0], bins=20, alpha=0.5, color=COLORS[node_idx], label=f'{label_test[node_idx]}')

    axs[0, 1].set_title("RSSI Distribution")
    axs[0, 1].set_xlabel("RSSI (dBm)")
    axs[0, 1].set_ylabel("Frequency")
    axs[0, 1].legend()
    axs[0, 1].grid(True)

    # --- ROW 2, COL 1: SNR over time ---
    for node_idx in range(len(snr_collection)):
        y_snr_axis = snr_collection[node_idx][0]
        x_axis = x_axis_collection[node_idx][0]
        axs[1, 0].plot(x_axis, y_snr_axis, color=COLORS[node_idx], marker='x', label=f'{label_test[node_idx]}', alpha=0.5)

    axs[1, 0].set_title("SNR over Time")
    axs[1, 0].set_xlabel("# Iteration")
    axs[1, 0].set_ylabel("SNR (dB)")
    axs[1, 0].legend()
    axs[1, 0].grid(True)

    # --- ROW 2, COL 2: SNR Histogram ---
    for node_idx in range(len(snr_collection)):
        axs[1, 1].hist(snr_collection[node_idx][0], bins=20, alpha=0.5, color=COLORS[node_idx], label=f'{label_test[node_idx]}')

    axs[1, 1].set_title("SNR Distribution")
    axs[1, 1].set_xlabel("SNR (dB)")
    axs[1, 1].set_ylabel("Frequency")
    axs[1, 1].legend()
    axs[1, 1].grid(True)

    plt.tight_layout()
    plt.show()

def show_results(multiple_data_container):
    """
    Shows the results previously read and stored by the method read_rx_csv_file.
    """
    COLORS = ['#EE7733', '#0077BB', '#33BBEE', '#EE3377', '#CC3311', '#009988', '#BBBBBB']

    x_axis_collection = []
    y_axis_collection = []
    rssi_collection = []
    snr_collection= []
    x_rssi_collection = []
    
    node_id = 0
    for node_all_data in multiple_data_container:
        if node_all_data != []:
            x_axis_per_node = []
            y_axis_per_node = []
            rssi_per_node = []
            snr_per_node = []
            x_rssi_per_node = []
            for node_container in node_all_data:
                if (node_container['msg_type'] == 'CADTestBcnTx') and (len(node_container['time']) != 0):
                    x_axis_per_node.append('beacn_transmitted')
                    bcn_transmitted = sum(node_container['time'])
                    y_axis_per_node.append(bcn_transmitted)
                
                elif (node_container['msg_type'] == 'CADTestDataTx') and (len(node_container['time']) != 0):
                    x_axis_per_node.append('data_frame_transmitted')
                    data_transmitted = sum(node_container['time'])
                    y_axis_per_node.append(data_transmitted)
                
                elif (node_container['msg_type'] == 'CADTestBcnRx') and (len(node_container['time']) != 0):
                    x_axis_per_node.append(f'beacn_received [node {node_id}]')
                    bcn_received = len(node_container['time'])
                    y_axis_per_node.append(bcn_received)
                    rssi_per_node.append(node_container['rssi'])
                    snr_per_node.append(node_container['snr'])
                    x_rssi_per_node.append(node_container['pkt_id'] - node_container['pkt_id'][0])

                elif (node_container['msg_type'] == 'CADTestDataRx') and (len(node_container['time']) != 0):
                    x_axis_per_node.append('data_frame_received [Rx mode]')
                    data_received = len(node_container['time'])
                    y_axis_per_node.append(data_received)

                elif (node_container['msg_type'] == 'CADTestCadDetection') and (len(node_container['time']) != 0):
                    x_axis_per_node.append('busy_channel [CAD mode]')
                    busy_chann = sum(node_container['cad_detection'])
                    y_axis_per_node.append(busy_chann)

            if len(x_axis_per_node) != 0:
                x_axis_collection.append(x_axis_per_node)
                y_axis_collection.append(y_axis_per_node)
                rssi_collection.append(rssi_per_node)
                x_rssi_collection.append(x_rssi_per_node)
                snr_collection.append(snr_per_node)
        node_id = node_id + 1

    plt.figure(figsize=(12, 8))
    plt.subplot(1, 1, 1)
    # print(node_all_data)
    for node_idx in range(len(y_axis_collection)):
        x_axis = x_axis_collection[node_idx]
        y_axis = y_axis_collection[node_idx]
        print(f'x_axis: {x_axis}')
        print(f'y_axis: {y_axis}')
        if ('busy_channel' in x_axis[1]):
            plt.bar(x_axis, y_axis, color=COLORS[node_idx], width=0.4, label=f'Node: {node_idx + 1}, busy_channel/beacn_received = {y_axis[1]/y_axis[0]:.3f}', alpha=0.6)
        elif ('data_frame_received' in x_axis[1]):
            plt.bar(x_axis, y_axis, color=COLORS[node_idx], width=0.4, label=f'Node: {node_idx + 1}, data_frame_received/beacn_received = {y_axis[1]/y_axis[0]:.3f}', alpha=0.6)

    # plt.scatter(x_axis, y_axis)
    plt.ylabel('# of times', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    show_rssi_snr(rssi_collection, snr_collection, x_rssi_collection)

def main():

    multiple_data_container = []
    for node_id in _NODES_ID:
        print(f'---- Node: {node_id}')
        name_data_file = str(node_id)
        multiple_data_container.append(read_rx_csv_file(name_data_file, _PATH_TEMPLATE, node_id, low_limit_pkt_id=_LOW_LIMIT_PKT_ID, high_limit_pkt_id=_HIGH_LIMIT_PKT_ID))

    show_results(multiple_data_container=multiple_data_container)

if __name__ == "__main__":
    main()