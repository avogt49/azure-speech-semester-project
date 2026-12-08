Architecture Description
-
This webapp consists of a backend file, main.py, which uses a secondary file, telemetry.py, and a frontend, index.html. 
The backend file is split into the pipeline stages; the process method calls all of the methods in the pipeline one by one and returns the result. 

Setup Instructions
-

to run locally, from the root directory of the project, run:
uvicorn main:app --reload

to deploy to aws, run 
az webapp start --resource-group [RESOURCE GROUP] --name [APP NAME]

az webapp deploy \
  --resource-group [RESOURCE GROUP] \
  --name [APP NAME] \
  --src-path app_v5.zip \
  --type zip

app.v5.zip is already included in the repo for convenience.

all CLI commands needed to provision your resources
-
//provision speech 
az cognitiveservices account create --name [name] --resource-group [rg] --kind SpeechServices --sku F0 --location westus2 --yes

//provision language
az cognitiveservices account create \
--name [name] \
--resource-group [rg] \
--kind TextAnalytics \
--sku F0 \
--location westus2 \
--yes

//provision log analytics 
az monitor log-analytics workspace create \
--resource-group [rg] \
--workspace-name [name] \
--location westus2

//provision app 
az appservice plan create --name [plan] --resource-group [rg] --sku F1 --is-linux --location swedencentral

az webapp create --resource-group [rg] --plan [plan] --name [name] --runtime "PYTHON:3.11"

//cosmos db
az cosmosdb create --name [name] --resource-group [rg]--locations regionName="westus2" --enable-free-tier true

az cosmosdb sql database create --account-name [name]--resource-group [rg] --name "SpeechProjectDB"

az cosmosdb sql container create --account-name [name] --resource-group [rg] --database-name "SpeechProjectDB" --name "Reports" --partition-key-path "/id"

//blobstore
az storage account create --name [name] --resource-group [rg] --location “westus2”  --sku Standard_LRS --kind StorageV2 --access-tier Hot --allow-blob-public-access true


Short description of two Part I extensions
-
First Part I extension is storing past reports to cosmos db and blobstore.
Second Part I extension is a price analysis, which did not impact this app, as it still runs on the free tier. 
See full report for more details.