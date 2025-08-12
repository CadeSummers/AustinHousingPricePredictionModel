import torch #torch for pytorge
import os
import sys
import pandas as pd
from torch.utils.data import Dataset, DataLoader, TensorDataset #we need to create a class to inherit from dataset
from torch.utils.data.dataset import random_split
import torch.nn as nn
import torch.optim as optim

#Mount drive
#from google.colab import drive
#drive.mount('/content/drive')

#print(os.listdir('/content/drive/MyDrive/Colab Notebooks/TensorflowDataSets'))
#file_path = '/content/drive/MyDrive/Colab Notebooks/TensorflowDataSets/austinHousingData.csv'

file_path = r"C:\Users\cadet\OneDrive\Desktop\Price Prediction Model\austinHousingData.csv"

#turn csv into a df
df = pd.read_csv(file_path)

#lets drop the data we don't need before putting it into a class
'''
columns are : Index(['zpid', 'city', 'streetAddress', 'zipcode', 'description', 'latitude',
       'longitude', 'propertyTaxRate', 'garageSpaces', 'hasAssociation',
       'hasCooling', 'hasGarage', 'hasHeating', 'hasSpa', 'hasView',
       'homeType', 'parkingSpaces', 'yearBuilt', 'latestPrice',
       'numPriceChanges', 'latest_saledate', 'latest_salemonth',
       'latest_saleyear', 'latestPriceSource', 'numOfPhotos',
       'numOfAccessibilityFeatures', 'numOfAppliances', 'numOfParkingFeatures',
       'numOfPatioAndPorchFeatures', 'numOfSecurityFeatures',
       'numOfWaterfrontFeatures', 'numOfWindowFeatures',
       'numOfCommunityFeatures', 'lotSizeSqFt', 'livingAreaSqFt',
       'numOfPrimarySchools', 'numOfElementarySchools', 'numOfMiddleSchools',
       'numOfHighSchools', 'avgSchoolDistance', 'avgSchoolRating',
       'avgSchoolSize', 'MedianStudentsPerTeacher', 'numOfBathrooms',
       'numOfBedrooms', 'numOfStories', 'homeImage'],
      dtype='object')
'''

#all the numerical columns we can put here
numerical_cols = df.select_dtypes(include=['number', 'bool']).columns.tolist()
print(numerical_cols)

#all the non-numerical columns we can put here
#non_numerical_cols = df.select_dtypes(include=['object']).columns.tolist()
#print(non_numerical_cols)

#of the nonnumeric fields, we can purge these
#streetAddress, description, latestPriceSource, homeImage
#We can also drop latest_saledate as it's nonnumeric and we gain sufficient information from latest_salemonth and latest_saleyear
#the rest, we want to make into a dictionary, where a numeric value corresponds to a dict entry
df.drop(['streetAddress', 'description', 'latestPriceSource', 'homeImage', 'latest_saledate'], axis=1, inplace=True)

#in the spirit of also cutting down on unessecary data, let's also drop the seemingly numeric columns that we won't need either:
#zip code, while being potentially important, is more of a location identifier like city than an integer or float. Considering we have city already we can drop it.
#We could also drop 'numOfPhotos', but in the spirit of analysis, it might be interesting to see if there's a correlation between how many photos a home has and how much it sells for
df.drop(['zpid', 'zipcode', 'latitude', 'longitude'], axis=1, inplace=True)

#lets adjust all the types of the columns to be an int, once again, to be in line with pytorch
for col in df.select_dtypes(include=['bool']).columns:
    df[col] = df[col].astype(int)

#all the non-numerical columns we can put here
non_numerical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(non_numerical_cols)

#let's print all of the homeTypes
#for i in df['homeType'].unique():
#  print(i)
#print("----")
#and cities
#for j in df['city'].unique():
#  print(j)

#The 'Other' Column in hometypes only has 6 entries relative to our 15000 dataset.
#Also, as it's 'other', it's HIGHLY uncategorized and as a result not good data, lets purge this entry too
df = df[df['homeType'] != 'Other']

#seeing as there is only one entry for 'road', which is not a city in the Austin metro area, let's go ahead and remove it
#road_df = df.loc[df['city'] == 'road']
#print(len(road_df))
df = df[df['city'] != 'road']

#Now let's print all of the homeTypes, and note that we have clearer and more effective entries for each of these
for i in df['homeType'].unique():
  print(i)
print("----")
#and cities
for j in df['city'].unique():
  print(j)

#we are going to do two things:
#bind integer numbers to hometypes, where the integer is the key
#and then replace all the values inside of our dataframe where we encounter that hometype, with the new integer
home_type_dict = {}
i = 0
for home_type in df['homeType'].unique():
  home_type_dict[i] = df['homeType'].unique()[i]
  df.loc[df['homeType'] == home_type, 'homeType'] = i
  i += 1
df['homeType'] = df['homeType'].astype(int)

#and do the same for cities
city_dict = {}
j = 0
for city in df['city'].unique():
  city_dict[j] = df['city'].unique()[j]
  df.loc[df['city'] == city, 'city'] = j
  j += 1
#and just as homeType, for city, we need to change the dataframe to read the type as an int, and no longer an object
df['city'] = df['city'].astype(int)

#Seeing this, we have replaced our string data with a dict of ints, and prepared it for us in the next block
print(home_type_dict)
print("----")
print(city_dict)
print(df['homeType'].unique())
print(df['city'].unique())

#finally, let's extract the latestPrice column and conver it into a tensor, we'll let this be our target:
#Let's extract the Pandas Series
price_series = df['latestPrice']

#Convert to NumPy Array (pd series -> numpy array)
price_numpy = price_series.to_numpy()

#Convert to PyTorch Tensor (as float32) (numpy array -> tensor)
price_tensor = torch.tensor(price_numpy, dtype=torch.float32)

#and let's remove latestPrice column
df.drop('latestPrice', axis=1, inplace=True)

print(df.columns)
print(price_tensor.shape)

#Let's create a class that inherits from Dataset
class HousingData(Dataset):

  #initialize a class of data with no transform
  def __init__(self, dataframe, transform=None):

    #store dataframe
    self.data = dataframe
    #store transform (None) value, can be overwritten on class creation
    self.transform = transform

  #if we call length of the class, let's just get the size of the df
  def __len__(self):
    return len(self.data)

  def __getitem__(self, idx):

    #TODO change this, we want our target to be the latest price of home value data in austin circa 2021.
    #We need to seperate that target column from the other values
    #TODO we also need to seperate the categorical (string) columns from the values we will use as float calculations
    #features = self.data.iloc[idx, :-1].values #TODO fix
    #categories = self.data.iloc[idx, :].values #TODO fix
    #target = self.data.iloc[idx, -1] # TODO fix
    #features = torch.tensor(features, dtype=torch.float32)
    #categories = torch.tensor(categories, dtype=torch.string)
    #target = torch.tensor(target, dtype=torch.float32)

    return self.data.iloc[idx]


@property
def classes(self):
  return self.data.classes

#And let's instatiate it

AustinHousingData = HousingData(df)
print(len(AustinHousingData.data.columns))


from re import A
import torch
import torch.nn as nn
import torch.optim as optim

# Define the HousingPricePredictor model
class HousingPricePredictor(nn.Module):
    """
    A neural network model for predicting Austin home prices based on various features.
    This model uses a series of fully connected (linear) layers with ReLU activations
    and Dropout for regularization, culminating in a single output for the predicted price.
    """

    def __init__(self, input_size):
        """
        Initializes the HousingPricePredictor model.

        Args:
            input_size (int): The number of input features for each home.
                              This should correspond to the number of columns
                              in your preprocessed Austin home price dataset
                              (e.g., square footage, number of bedrooms, bathrooms, etc.).
        """
        # Call the constructor of the parent class (nn.Module)
        super(HousingPricePredictor, self).__init__()

        # Define the sequential layers of the neural network.
        # This acts as the "feature extractor" and "regressor" combined.
        # We'll use multiple linear layers to learn complex relationships.

        # Layer 1: Input layer to a hidden layer
        # input_size: number of features in your dataset (e.g., 10 for 10 features)
        # 256: number of neurons in the first hidden layer. This is a hyperparameter
        #      you can tune.
        self.fc1 = nn.Linear(input_size, 256)
        # Activation function: ReLU (Rectified Linear Unit) introduces non-linearity.
        self.relu1 = nn.ReLU()
        # Dropout: Randomly sets a fraction of input units to 0 at each update
        #          during training time, which helps prevent overfitting.
        # 0.3: dropout probability (30% of neurons will be dropped out).
        self.dropout1 = nn.Dropout(0.3)

        # Layer 2: First hidden layer to second hidden layer
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)

        # Layer 3: Second hidden layer to third hidden layer
        self.fc3 = nn.Linear(128, 64)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.2) # Slightly less dropout for deeper layers

        # Output Layer: Third hidden layer to the final output (predicted price)
        # 64: input size from the previous layer
        # 1: output size, as we are predicting a single continuous value (the price).
        #    No activation function here, as we want the raw continuous output.
        self.output_layer = nn.Linear(64, 1)

    def forward(self, x):
        """
        Defines the forward pass of the model.

        Args:
            x (torch.Tensor): The input tensor containing home features.
                              Expected shape: (batch_size, input_size).

        Returns:
            torch.Tensor: The predicted home prices.
                          Expected shape: (batch_size, 1).
        """
        # Pass the input through the first fully connected layer, then ReLU, then Dropout
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        # Pass through the second set of layers
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        # Pass through the third set of layers
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.dropout3(x)

        # Pass through the final output layer to get the prediction
        output = self.output_layer(x)

        return output

# --- Example Usage (Conceptual) ---

# IMPORTANT: You need to determine your actual input_size based on your dataset.
# For example, if you have 10 features (e.g., sq_ft, num_beds, num_baths, year_built, etc.)
# after preprocessing, then input_size would be 10.
# Let's assume you have 15 features for this example:
example_input_size = 15

# Instantiate the model
dummy_model = HousingPricePredictor(input_size=example_input_size)
print("Model Architecture:")
print(dummy_model)

# Create a dummy input tensor (e.g., a batch of 4 homes with 15 features each)
# In a real scenario, this would be your actual preprocessed data.
dummy_input = torch.randn(4, example_input_size) # 4 samples, 15 features each

# Perform a forward pass
predicted_prices = dummy_model(dummy_input)

print("\nDummy Input Shape:", dummy_input.shape)
print("Predicted Prices Shape:", predicted_prices.shape)
print("Example Predicted Prices (first 2):", predicted_prices[:2].tolist())

# --- Next Steps (Conceptual) ---
# 1. Define a Loss Function for Regression (e.g., Mean Squared Error)
#    criterion = nn.MSELoss()

# 2. Define an Optimizer (e.g., Adam)
#    optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. Training Loop:
#    For each epoch:
#        For each batch of data:
#            - Zero the gradients: optimizer.zero_grad()
#            - Forward pass: outputs = model(inputs)
#            - Calculate loss: loss = criterion(outputs, targets)
#            - Backward pass: loss.backward()
#            - Update weights: optimizer.step()
#        - (Optional) Evaluate on validation set

model = HousingPricePredictor(input_size=len(df.columns))
print("Model Architecture:")
print(model)

#print(type(df.values))
#print(df.info())
print(AustinHousingData.data.info())

#convert dataframe to tensor, and then standardize all tensor element values to floats
full_tensor = torch.from_numpy(AustinHousingData.data.values).float()#, dtype=torch.float32)

print("\nEntire DataFrame as a single tensor:")
print(full_tensor)
print(full_tensor.shape)

#We need to turn our dataframe of tensors into a tensor dataset, create a batch size, and then load into a data loader


#full tensor will be our features, price tensor will be our target
train_dataset = TensorDataset(full_tensor, price_tensor)
# DataLoader helps to iterate over the dataset in batches
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# 2. Define Loss Function and Optimizer
# Loss Function: Mean Squared Error (MSE) is common for regression
criterion = nn.MSELoss()
# Optimizer: Adam is a popular choice for deep learning
learning_rate = 0.001
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 3. Training Loop
num_epochs = 50 # Number of times to iterate over the entire dataset

print("\nStarting Training...")
for epoch in range(num_epochs):
    model.train() # Set the model to training mode (important for Dropout)
    running_loss = 0.0
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        # 1. Zero the gradients
        # This clears old gradients from the previous step, preventing accumulation.
        optimizer.zero_grad()

        # 2. Forward pass
        # Pass the input features through the model to get predictions
        outputs = model(inputs)

        # 3. Calculate the loss
        # Compare the model's predictions with the actual target prices
        loss = criterion(outputs, targets)

        # 4. Backward pass (backpropagation)
        # Computes the gradient of the loss with respect to the model's parameters
        loss.backward()

        # 5. Update weights
        # Adjusts the model's parameters based on the computed gradients
        optimizer.step()

        running_loss += loss.item() * inputs.size(0) # Accumulate loss for the epoch

    # Calculate average loss for the epoch
    epoch_loss = running_loss / len(train_dataset)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

print("Training Finished!")

model.eval()

with torch.no_grad():
    test_outputs = model(full_tensor)
    total_loss = criterion(test_outputs, price_tensor)#0.0
    print(f"Test Loss: {total_loss.item():.4f}")
    for inputs, targets in train_loader:
        outputs = model(inputs)


'''
{0: 'Single Family', 1: 'Residential', 2: 'Mobile / Manufactured', 3: 'Townhouse', 4: 'Condo', 5: 'Vacant Land', 6: 'Multiple Occupancy', 7: 'Apartment', 8: 'MultiFamily'}
{0: 'pflugerville', 1: 'del valle', 2: 'austin', 3: 'driftwood', 4: 'manor', 5: 'dripping springs', 6: 'manchaca', 7: 'west lake hills'}
Index(['city', 'propertyTaxRate', 'garageSpaces', 'hasAssociation',
       'hasCooling', 'hasGarage', 'hasHeating', 'hasSpa', 'hasView',
       'homeType', 'parkingSpaces', 'yearBuilt', 'numPriceChanges',
       'latest_salemonth', 'latest_saleyear', 'numOfPhotos',
       'numOfAccessibilityFeatures', 'numOfAppliances', 'numOfParkingFeatures',
       'numOfPatioAndPorchFeatures', 'numOfSecurityFeatures',
       'numOfWaterfrontFeatures', 'numOfWindowFeatures',
       'numOfCommunityFeatures', 'lotSizeSqFt', 'livingAreaSqFt',
       'numOfPrimarySchools', 'numOfElementarySchools', 'numOfMiddleSchools',
       'numOfHighSchools', 'avgSchoolDistance', 'avgSchoolRating',
       'avgSchoolSize', 'MedianStudentsPerTeacher', 'numOfBathrooms',
       'numOfBedrooms', 'numOfStories'],
      dtype='object')'''

#CITIES:
#{0: 'pflugerville', 1: 'del valle', 2: 'austin', 3: 'driftwood', 4: 'manor', 5: 'dripping springs', 6: 'manchaca', 7: 'west lake hills'}

#HOME TYPES:
#{0: 'Single Family', 1: 'Residential', 2: 'Mobile / Manufactured', 3: 'Townhouse', 4: 'Condo', 5: 'Vacant Land', 6: 'Multiple Occupancy', 7: 'Apartment', 8: 'MultiFamily'}

#True = 1
home_features_list = [
    2,       # city
    1.98,    # propertyTaxRate
    2,       # garageSpaces
    1,       # hasAssociation (HOA) (binary)
    1,       # hasCooling (bin)
    1,       # hasGarage (bin)
    0,       # hasHeating (bin)
    1,       # hasSpa (bin)
    0,       # hasView (bin)
    0,       # homeType
    2,       # parking spaces
    2018,    # year built
    3,       # numPriceChanges
    1,       # latest_salemonth
    2019,    # latest_saleyear
    15,      # numOfPhotos
    3,       # numOfAccessibilityFeatures
    4,       # numOfAppliances
    1,       # numOfParkingFeatures
    1,       # numOfPatioAndPorchFeatures
    2,       # numOfSecurityFeatures
    0,       # numOfWaterfrontFeatures
    3,       # numOfWindowFeatures,
    3,       # numOfCommunityFeatures,
    8620,    # lotSizeSqFt
    2560,    # livingAreaSqFt
    2,       # numOfPrimarySchools
    2,       # numOfElementarySchools
    1,       # numOfMiddleSchools
    1,       # numOfHighSchools
    3,       # avgSchoolDistance
    5,       # avgSchoolRating
    1025,    # avgSchoolSize
    12,      # MedianStudentsPerTeacher
    2,       # numOfBathrooms
    2,       # numOfBedrooms
    1        # numOfStories
]

#custom_input = input("Enter Home Details via Command Line? 1 = Yes, 0 = No")
#if custom_input == 1:
#
#  i = 0
#  while i < len(home_features_list):
#    input("Press Enter")
#    print(list(df.columns)[i])
#    i+=1
#print('done')

# Convert the list of features to a PyTorch tensor and ensure it's float32
# Reshape to (1, example_input_size) for a single sample prediction
new_home_features_tensor = torch.tensor(home_features_list).float().reshape(1, -1)


# Ensure the input size matches the model's expected input size
if new_home_features_tensor.shape[1] != len(df.columns):
    print(f"Error: Input features count ({new_home_features_tensor.shape[1]}) does not match model's expected input size ({len(df.columns)}).")
else:
    # 3. Make the prediction
    # Use torch.no_grad() to disable gradient calculations, which saves memory
    # and speeds up computation during inference.
    with torch.no_grad():
        predicted_price_tensor = model(new_home_features_tensor)

    # 4. Extract the predicted price
    # The output is a tensor, typically (1, 1) for a single prediction.
    # Use .item() to get the Python scalar value.
    predicted_price = predicted_price_tensor.item()

    #597,672.00 -> 736,999.02
    #523,769.00 -> 645,868.04

    #homes have fallen by 12.4% in the austin Area since 2021 (source: https://www.zillow.com/homedetails/17500-Emperador-Dr-Round-Rock-TX-78664/455599746_zpid/)
    #while at the same time Inflation has risen overall roughly 18.6% since 2021 (source: https://www.usinflationcalculator.com/inflation/current-inflation-rates/)
    #Overall, this means prices have raised roughly 6.2% across the area

    print(f"\nFeatures for new home: {home_features_list}")
    print(f"2021 Predicted Home Price: ${predicted_price:,.2f}")
    print(f"2025 price adjust for inflation ${predicted_price*1.062:,.2f}")