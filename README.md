GRIDLAB-D version 5.3.0\
Python Version 3.15.0

Figures Folder includes my results of the project including extra csv files. This folder is not required, but may be useful for zooming in or comparing tables.\
PlotGridLABD, GridLAB_Plot, and GridLab-D were each treated as IDE repositories with their own respective folders shown here.\
Each interact independently, but GridLab-D\IEEE_4_Node_Feeder_Exercise-main\ creates and holds the necessary files for the python plotters.\
Information on how to run these are below.

-----------

PlotGridLABD will use the meter_pole.csv generated from the Gridlab-D glm in it's own repository to create a png of figure 3 from the report, showing total real power, reactive power, and collective energy of the 400kVA poletop transformer.\
Use 'python3 PlotGridLABD.py' to run. If you need a different file to read the .csv, change it inside of the code.

GridLAB_Plot contains the rest of the AI (Claude) assisted plots that work on data produced in the IEEE_4_Node_Feeder_Exercise-main\IEEE_Node_4_Feeder_splitpole.glm file. Plots that do not require ZIP files can be pointed to the base folder .\IEEE_4_Node_Feeder_Exercise-main where the data populates after each run.

For plots that use the ZIP cases, point to the .\cases folder:\
GridLab-D\IEEE_4_Node_Feeder_Exercise-main\cases

The format of the folders are:\
.\cases\15kVA\
.\cases\25kVA\
.\cases\cI\
.\cases\cP\
.\cases\cZ\
.\cases\mix

These folders are populated at start; however, if you wish to run your own ZIP cases, you must run the .glm file shown below and manually relocate all .csv results to each respective folder.\
NOTE: The plots running 15kVA and 25kVA use the folder name as the base rated apparent power!

To run the plots:\
python3 python_plot.py --data ".\GridLab-D\IEEE_4_Node_Feeder_Exercise-main\"

or for the ZIP cases:\
python3 python_plot.py --data ".\GridLab-D\IEEE_4_Node_Feeder_Exercise-main\cases"

-----------------

GridLab-D folder contains the original repo used for the project.\
The .glm is located in GridLab-D\IEEE_4_Node_Feeder_Exercise-main\IEEE_Node_4_Feeder_splitpole.glm

To run, use powershell or cmd in the IEEE_4_Node_Feeder_Exercise-main directory:\
gridlabd .\IEEE_Node_4_Feeder_splitpole.glm

The above will populate the directory with .csv files of your current run.\
Required:\
GridLab-D\IEEE_4_Node_Feeder_Exercise-main\house_profiles_datasets\<Profiles>.csv\
GridLab-D\IEEE_4_Node_Feeder_Exercise-main\water_draw.csv

Make sure that the folder house_profiles_datasets have all 120 profiles, any profile that wants to be read may need the header commented out with a "#" for the data to read correctly. Profiles 50, 103, and 120 are already formatted.
