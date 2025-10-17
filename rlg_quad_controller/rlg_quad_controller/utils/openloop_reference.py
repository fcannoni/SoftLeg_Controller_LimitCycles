import csv

#cycle reference fa predizione online, qui invece uso la traiettoria in cui la predizione e' fatta a monte... e' come se predicessi dalle CI cosa devo fare in tuto l'arco di tempo

# --- Lettura di q_PRR.csv ---
q_PRR_list = []
with open('q_PRR_hi025mu1f350hj005hl03.csv', newline='') as f_prr:  #parametri dell'esperimento sono i valori nel nome del csv
    reader_prr = csv.reader(f_prr)
    headers = next(reader_prr)  # salta l’intestazione
    for row in reader_prr:
        # row è [q1, q2]
        q1, q2 = row
        q_PRR_list.append([float(q1), float(q2)])

# --- Lettura di q_dot_PRR.csv ---
q_dot_PRR_list = []
with open('q_dot_PRR_hi025mu1f350hj005hl03.csv', newline='') as f_dprr:
    reader_dprr = csv.reader(f_dprr)
    headers = next(reader_dprr)  # salta l’intestazione
    for row in reader_dprr:
        # row è [qdot1, qdot2]
        dq1, dq2 = row
        q_dot_PRR_list.append([float(dq1), float(dq2)])

# Verifica
print("Prime 5 posizioni (q_PRR):", q_PRR_list[:5])
print("Prime 5 velocità (q_dot_PRR):", q_dot_PRR_list[:5])
