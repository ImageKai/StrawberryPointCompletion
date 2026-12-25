# PC_release evaluation on 59 field fruits

Each model folder contains one binary XYZ PLY prediction per fruit. The 2,048 points are in the same coordinates as the inputs. Join per_fruit.csv to the release manifest by model_id. Summary values give each fruit equal weight.

The GPU driver was unavailable. evaluate.py uses PyTorch 2.7 on CPU with the local model layers and forward methods, skipping training dependencies and removing the PCN folding grid's CUDA placement. Both checkpoints loaded strictly. Run with ~/anaconda3/envs/sam3/bin/python PC_release_results/evaluate.py from PC_dataset with both source checkouts in their original locations. Rerunning overwrites the results.

Both models use identical scoring. CDL1 is the average of the two directional mean nearest-neighbor distances. CDL2 sums the directional mean squared distances. Both columns use a factor of 1,000. The original P2C runner uses 10,000, so multiply these two columns by ten to compare scales. GT_to_pred_squared_x10000 measures one direction only. F-score uses a distance threshold of 0.01. The CUDA EMD metric was omitted.

Volumes are 3D convex hull volumes multiplied by 1,000. Error is prediction minus reference. MAE, RMSE, MAPE and R² compare predicted volumes directly with reference volumes. All predictions were generated from partial inputs before comparison with the field table.
