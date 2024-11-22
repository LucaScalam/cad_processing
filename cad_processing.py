import numpy as np
import matplotlib.pyplot as plt
import csv
from datetime import datetime
import seaborn as sns

### Params to configure
NODE_IDS = ['1','2']
TEST_ID = '005'
PATH_TEMPLATE = 'data/test{}/{}.log'
PREAMBLE_LENGTH_SYMBOLS = 24

### In case not all the data from the file must me processed, the TEST_END value indicates
### the last time to be considered. If TEST_END = 0, no end is considered, and all the file
### will be processed.

### Colors for plots
colors = ['#EE7733', '#0077BB', '#33BBEE', '#EE3377', '#CC3311', '#009988', '#BBBBBB']


### Flags

def read_rx_csv_file(file_name, path_template, msg_type, time_field_name):
    """
    Method to read a csv file corresponding to the test 'TEST_ID'. The results
    are returned in a set of lists, where each contains the different parameters
    (freq, snr, etc) of each measurement.
    """
    f = open(path_template.format(TEST_ID, file_name), 'r')
    csvreader = csv.reader(f, delimiter=';')
    header = next(csvreader)

    time_data = []
    source_id = []
    sf = []
    bw = []
    pkt_id = []
    rssi = []
    snr = []
    raw_snr = []
    freq = []

    for row in csvreader:
        if (len(row) > 1):
            for j in range(len(row)):
                row_fields = row[j].split(": ")
                if ((' ' + msg_type) in row_fields[0]):
                    time_field = row[j+1].split(": ")
                    if ((' ' + time_field_name) in time_field[0]):
                        time_data.append(int(time_field[1].split(" ")[0]))
                        source_id.append(int(row[j+2].split(": ")[1]))
                        sf.append(int(row[j+3].split(": ")[1]))
                        bw.append(int(row[j+4].split(": ")[1]))
                        pkt_id.append(int(row[j+5].split(": ")[1]))
                        rssi.append(int(row[j+7].split(": ")[1]))
                        snr.append(int(row[j+8].split(": ")[1]))
                        raw_snr.append(int(row[j+9].split(": ")[1]))
                        freq.append(int(row[j+10].split(": ")[1]))

    f.close()
    assert (len(freq) == len(time_data)), "Freq and Time date have different sizes"

    return np.array(time_data), np.array(source_id), np.array(sf), np.array(bw), np.array(pkt_id), np.array(rssi), np.array(snr), np.array(raw_snr), np.array(freq)


def find_closest_index(arr, target):
    """
    Finds the index of the closest value in the array to target
    """

    closest_index = np.abs(arr - target).argmin()
    return closest_index

def show_rx_and_timeout(time_data_cad_rx, freq_cad_rx, time_data_cad_tout, freq_cad_tout, pkt_id_cad_rx):
    """
    Method to plot the different packets receveid and also all the timeouts generated. 
    The timeout could be generated due to the size of the preamble (it is too small), or
    because the CAD did a false positive in the detection.
    """

    plt.figure(figsize=(12, 8))
    plt.suptitle(r'Test {}, Preamble Symbols: {}'.format(TEST_ID, PREAMBLE_LENGTH_SYMBOLS))

    ### To limit time
    data_start_rx = 0
    data_start_tout = 0
    data_end_rx = find_closest_index(time_data_cad_rx, 1200)
    data_end_tout = find_closest_index(time_data_cad_tout, 1200)

    # data_end_rx = len(time_data_cad_rx)
    # data_end_tout = len(time_data_cad_tout)

    new_shortened_data_rx = time_data_cad_rx[data_start_rx:data_end_rx]
    new_shortened_freq_rx = freq_cad_rx[data_start_rx:data_end_rx]
    new_shortened_pkt_id = pkt_id_cad_rx[data_start_rx:data_end_rx]

    new_shortened_freq_tout = freq_cad_tout[data_start_rx:data_end_tout]
    new_shortened_data_tout = time_data_cad_tout[data_start_tout:data_end_tout]


    y_axis_cad_rx = np.ones((len(new_shortened_data_rx)))
    y_axis_tout_rx = np.ones((len(new_shortened_data_tout))) * 1

    plt.subplot(1, 1, 1)

    plt.scatter(new_shortened_data_rx, new_shortened_freq_rx/1e6, color = colors[4], alpha=.6, label='Total pkt rx success: {}'.format(len(y_axis_cad_rx)))
    plt.scatter(new_shortened_data_tout, new_shortened_freq_tout/1e6, color = colors[5], alpha=.6, label='Total rx timeout: {}'.format(len(y_axis_tout_rx)))

    plt.legend(loc = 'best', fontsize=12, prop={'size': 12}, title="Msgs received: {}".format(len(np.unique(new_shortened_pkt_id))), framealpha=1)
    # plt.ylim(.8, 1.2)
    
    ### remove numbers from y axis
    # plt.gca().set_yticklabels([])
    
    plt.ylabel(r'Channel [MHz]', fontsize=12)
    plt.xlabel(r'Time [s]', fontsize=12)
    # plt.xlabel(r'Synch Offset [$\mu s$]', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    # plt.savefig("sth.pdf", format="pdf", bbox_inches="tight")
    plt.show()




def main():

    name_data_file = 'test'
    time_data_cad_rx, source_id, sf, bw, pkt_id_cad_rx, rssi, snr, raw_snr, freq_cad_rx = read_rx_csv_file(name_data_file, PATH_TEMPLATE, 'CADTEST_RX', 'CAD Rx Time')
    time_data_cad_tout, source_id, sf, bw, pkt_id_cad_tout, rssi, snr, raw_snr, freq_cad_tout = read_rx_csv_file(name_data_file, PATH_TEMPLATE, 'CADTEST_TOUT', 'CAD Timeout Time')
    # print(time_data_cad_rx)
    # print(freq_cad_rx)
    # print(time_data_cad_tout)
    # print(freq_cad_tout)

    show_rx_and_timeout(time_data_cad_rx, freq_cad_rx, time_data_cad_tout, freq_cad_tout, pkt_id_cad_rx)

if __name__ == "__main__":
    main()