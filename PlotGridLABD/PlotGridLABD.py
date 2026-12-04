import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# 1. Load the CSV file
file_path = 'meter_pole.csv'

# 'comment="#"' skips GridLAB-D metadata headers if present.
with open(file_path, 'r') as f:
  first_line = ''
  for line in f:
    if not line.strip().startswith('#') and line.strip():
      first_line = line.strip()
      break

# If the first non-comment line starts with a digit (like '2025-...'), there is no header
has_header = not first_line[0].isdigit()

if has_header:
  df = pd.read_csv(file_path, comment='#')
  df.columns = df.columns.str.strip()
else:
  df = pd.read_csv(
      file_path,
      comment='#',
      header=None,
      names=[
          'timestamp',
          'measured_real_power',
          'measured_reactive_power',
          'measured_real_energy',
      ],
  )

# 2. Parse the timestamp safely (converting to string first avoids .str accessor errors)
df['timestamp'] = pd.to_datetime(
    df['timestamp'].astype(str).str.replace(r'\s+[A-Z]{3,4}$', '', regex=True)
)

# 3. Create a 3-panel stacked plot (ideal for different units: W, VAR, Wh)
fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 9), sharex=True)

# Plot Real Power
axes[0].plot(
    df['timestamp'],
    df['measured_real_power'],
    color='#1f77b4',
    linewidth=1.5,
)
axes[0].set_ylabel('Real Power (W)')
axes[0].set_title('Power and Energy Measurements')
axes[0].grid(True, linestyle='--', alpha=0.6)

# Plot Reactive Power
axes[1].plot(
    df['timestamp'],
    df['measured_reactive_power'],
    color='#ff7f0e',
    linewidth=1.5,
)
axes[1].set_ylabel('Reactive Power (VAR)')
axes[1].grid(True, linestyle='--', alpha=0.6)

# Plot Real Energy
axes[2].plot(
    df['timestamp'],
    df['measured_real_energy'],
    color='#2ca02c',
    linewidth=1.5,
)
axes[2].set_ylabel('Real Energy (Wh)')
axes[2].set_xlabel('Time (PST)')
axes[2].grid(True, linestyle='--', alpha=0.6)

# 4. Format the x-axis dates nicely
axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
fig.autofmt_xdate()  # Rotates dates to prevent overlapping

# 5. Adjust layout and save as PNG
plt.tight_layout()
plt.savefig('power_measurements.png', dpi=300)
plt.close()

print('Plot successfully saved as power_measurements.png')
