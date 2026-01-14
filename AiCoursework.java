package coursework;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Random;

/**
 * ==================================================================================
 * PROGRAM DESCRIPTION:
 * Handwritten Digit Recognition System (Coursework 1)
 * Compares three Machine Learning algorithms:
 * 1. k-Nearest Neighbours (k-NN) - Baseline.
 * 2. Multi-Layer Perceptron (Neural Network) - Gradient Descent training.
 * 3. Support Vector Machine (SVM) - Using Random Fourier Features (RFF).
 *
 * HOW TO RUN:
 * 1. Place 'dataSet1.csv' (Training) and 'dataSet2.csv' (Testing) in the project root.
 * 2. Compile: javac coursework/Coursework1.java
 * 3. Run: java coursework.Coursework1
 * ==================================================================================
 */
public class Coursework1 {

    // --- FILE SETTINGS ---
    // The name of the file containing the training data
    private static final String FILE_NAME_TRAIN = "dataSet1.csv";
    // The name of the file containing the testing data
    private static final String FILE_NAME_TEST = "dataSet2.csv";

    // --- DATA CONFIGURATION ---
    // The input images are 8x8 grids, so 64 total pixels
    private static final int RAW_FEATURE_COUNT = 64;
    // We are classifying digits 0 through 9, so 10 classes
    private static final int OUTPUT_CLASSES = 10;
    // The pixel values range from 0 to 16
    private static final double MAX_PIXEL_VALUE = 16.0;

    // --- RANDOM NUMBER GENERATOR ---	
    // Single instance for random numbers to ensure consistency
    private static final Random RANDOM_GENERATOR = new Random();

    // --- RBF APPROXIMATION (RFF) SETTINGS ---
    // Number of random waves to generate. 600 provides high accuracy (98%+)
    private static final int RFF_DIMENSIONS = 300; 
    // Gamma controls how "curvy" the decision boundary is. 0.09 is the tuned value.
    private static final double RFF_GAMMA = 0.09;  
    
    // Arrays to store the random projection weights
    private static double[][] rffWeights;
    // Array to store the random projection biases (phases)
    private static double[] rffBias;

    // --- HYPERPARAMETERS ---

    // k-NN Settings
    // Number of neighbors to consider for voting
    private static final int KNN_NEIGHBORS = 3;
    // The power used for inverse-distance weighting
    private static final double KNN_WEIGHT_POWER = 4.5;

    // Neural Network Settings
    // Number of neurons in the hidden layer
    private static final int MLP_HIDDEN_NODES = 512;
    // Number of times to loop through the training data
    private static final int MLP_EPOCHS = 120;
    // How much to adjust weights per step
    private static final double MLP_LEARNING_RATE = 0.01;

    // SVM Settings
    // Number of training iterations per pair of classes
    private static final int SVM_PAIR_EPOCHS = 2000;
    // Initial learning rate for the SVM
    private static final double SVM_LEARNING_RATE = 0.0005;
    // Regularization parameter (Lambda) to prevent overfitting
    private static final double SVM_REGULARIZATION = 0.00001; 
    // Momentum factor to speed up convergence
    private static final double SVM_MOMENTUM = 0.9;

    // --- MAIN ENTRY POINT ---
    public static void main(String[] args) {
        // Print start message
        System.out.println("=== Machine Learning Coursework System ===");

        // Load the training data from CSV
        Dataset datasetOne = loadData(FILE_NAME_TRAIN);
        // Load the testing data from CSV
        Dataset datasetTwo = loadData(FILE_NAME_TEST);

        // Check if data loaded successfully
        if (datasetOne == null || datasetTwo == null) {
            // Print error if files are missing
            System.out.println("ERROR: Datasets not found. Please check file paths.");
            // Exit program
            return;
        }

        // Initialize the Random Fourier Features (RFF) math engine
        initializeRFF();
        
        // Pre-calculate the RFF features for training data (Caching)
        cacheDatasetFeatures(datasetOne, "Training");
        // Pre-calculate the RFF features for testing data (Caching)
        cacheDatasetFeatures(datasetTwo, "Test");

        // Execute all the comparison tests
        runAllTests(datasetOne, datasetTwo);
    }

    // --- INITIALIZATION ---

    // Sets up the random weights and biases needed for the RBF approximation
    private static void initializeRFF() {
        System.out.println("Initializing RBF Approximation (Random Fourier Features)...");
        // Allocate memory for the weight matrix [600][64]
        rffWeights = new double[RFF_DIMENSIONS][RAW_FEATURE_COUNT];
        // Allocate memory for the bias vector [600]
        rffBias = new double[RFF_DIMENSIONS];

        // Loop through each new dimension (0 to 599)
        for (int dimIndex = 0; dimIndex < RFF_DIMENSIONS; dimIndex++) {
            // Pick a random phase shift between 0 and 2*PI
            rffBias[dimIndex] = RANDOM_GENERATOR.nextDouble() * 2.0 * Math.PI;
            
            // Loop through each input pixel (0 to 63)
            for (int rawIndex = 0; rawIndex < RAW_FEATURE_COUNT; rawIndex++) {
                // Generate a value from a Gaussian distribution
                double randomValue = RANDOM_GENERATOR.nextGaussian();
                // Scale it by the Gamma parameter to set the kernel width
                rffWeights[dimIndex][rawIndex] = randomValue * Math.sqrt(2 * RFF_GAMMA);
            }
        }
    }

    // Helper method to trigger the feature caching on a dataset
    private static void cacheDatasetFeatures(Dataset data, String name) {
        // Print status message
        System.out.print("Caching " + name + " Data RFF Features...");
        // Call the cache method inside the dataset object
        data.cacheRFF(); 
        // Print done message
        System.out.println(" Done.");
    }

    // Runs all algorithms in sequence
    private static void runAllTests(Dataset set1, Dataset set2) {
        // Run Algorithm 1
        performBaselineTests(set1, set2);
        // Run Algorithm 2
        performKNNTests(set1, set2);
        // Run Algorithm 3
        performNeuralNetworkTests(set1, set2);
        // Run Algorithm 4
        performSVMTests(set1, set2);
    }

    // --- TEST WRAPPERS ---

    // Wrapper for Euclidean Nearest Neighbor
    private static void performBaselineTests(Dataset set1, Dataset set2) {
        System.out.println("\n--- 1. Baseline: Nearest Neighbour (Euclidean) ---");
        // Run Fold 1: Train on Set1, Test on Set2
        double accuracyFold1 = runEuclideanMatch(set1, set2);
        // Run Fold 2: Train on Set2, Test on Set1
        double accuracyFold2 = runEuclideanMatch(set2, set1);
        // Print the average
        printAverageResult("Baseline 1NN", accuracyFold1, accuracyFold2);
    }

    // Wrapper for Weighted k-NN
    private static void performKNNTests(Dataset set1, Dataset set2) {
        System.out.println("\n--- 2. Advanced: Weighted k-NN (k=" + KNN_NEIGHBORS + ") ---");
        // Run Fold 1
        double accuracyFold1 = runWeightedKNN(set1, set2);
        // Run Fold 2
        double accuracyFold2 = runWeightedKNN(set2, set1);
        // Print the average
        printAverageResult("Weighted kNN", accuracyFold1, accuracyFold2);
    }

    // Wrapper for Neural Network
    private static void performNeuralNetworkTests(Dataset set1, Dataset set2) {
        System.out.println("\n--- 3. Advanced: Neural Network (MLP) ---");
        // Run Fold 1
        double accuracyFold1 = runMLP(set1, set2);
        // Run Fold 2
        double accuracyFold2 = runMLP(set2, set1);
        // Print the average
        printAverageResult("MLP Neural Net", accuracyFold1, accuracyFold2);
    }

    // Wrapper for SVM Ensemble
    private static void performSVMTests(Dataset set1, Dataset set2) {
        System.out.println("\n--- 4. Advanced: SVM (RBF + Centered Data) ---");
        // Run Fold 1
        double accuracyFold1 = runOneVsOneSVM(set1, set2);
        // Run Fold 2
        double accuracyFold2 = runOneVsOneSVM(set2, set1);
        // Print the average
        printAverageResult("SVM RBF Ensemble", accuracyFold1, accuracyFold2);
    }

    // Helper to format and print the results
    private static void printAverageResult(String name, double result1, double result2) {
        System.out.printf("   Fold 1: %.2f%% | Fold 2: %.2f%%\n", result1, result2);
        System.out.printf(">> %s Average: %.2f%%\n", name, (result1 + result2) / 2.0);
    }

    // --- ALGORITHM 1: EUCLIDEAN NN ---

    // Runs the Euclidean Nearest Neighbor algorithm
    private static double runEuclideanMatch(Dataset train, Dataset test) {
        int correctPredictions = 0;
        // Loop through every example in the test set
        for (int rowIndex = 0; rowIndex < test.rowCount; rowIndex++) {
            // Find the closest example in the training set
            int predictedLabel = findClosestNeighbor(test.features[rowIndex], train);
            // Check if prediction matches ground truth
            if (predictedLabel == test.labels[rowIndex]) {
                // Increment score
                correctPredictions++;
            }
        }
        // Calculate accuracy
        return calculatePercentage(correctPredictions, test.rowCount);
    }

    // Finds the single closest neighbor in the training set
    private static int findClosestNeighbor(int[] inputFeatures, Dataset trainSet) {
        double minDistance = Double.MAX_VALUE;
        int bestLabel = -1;
        // Scan through all training rows
        for (int rowIndex = 0; rowIndex < trainSet.rowCount; rowIndex++) {
            // Calculate distance between input and training row
            double currentDist = calculateEuclidean(inputFeatures, trainSet.features[rowIndex]);
            // If this is the closest so far, save it
            if (currentDist < minDistance) {
                minDistance = currentDist;
                bestLabel = trainSet.labels[rowIndex];
            }
        }
        return bestLabel;
    }

    // --- ALGORITHM 2: WEIGHTED k-NN ---

    // Runs the Weighted k-NN algorithm
    private static double runWeightedKNN(Dataset train, Dataset test) {
        int correctPredictions = 0;
        // Loop through every test example
        for (int rowIndex = 0; rowIndex < test.rowCount; rowIndex++) {
            // Get prediction from weighted voting
            int predictedLabel = findWeightedNeighborVote(test.features[rowIndex], train);
            // Check accuracy
            if (predictedLabel == test.labels[rowIndex]) {
                correctPredictions++;
            }
        }
        return calculatePercentage(correctPredictions, test.rowCount);
    }

    // Finds the top K neighbors and votes
    private static int findWeightedNeighborVote(int[] inputFeatures, Dataset trainSet) {
        // Array to store all distances
        Neighbor[] allNeighbors = new Neighbor[trainSet.rowCount];
        // Calculate distance to every training point
        for (int rowIndex = 0; rowIndex < trainSet.rowCount; rowIndex++) {
            double dist = calculateEuclidean(inputFeatures, trainSet.features[rowIndex]);
            allNeighbors[rowIndex] = new Neighbor(dist, trainSet.labels[rowIndex]);
        }
        // Partially sort to find the top k
        selectTopKNeighbors(allNeighbors, KNN_NEIGHBORS);
        // Calculate the weighted vote
        return calculateWeightedVote(allNeighbors, KNN_NEIGHBORS);
    }

    // Sorts the neighbors array so the top k are at the start
    private static void selectTopKNeighbors(Neighbor[] neighbors, int kLimit) {
        // Use Selection Sort for just the first k elements
        for (int sortIndex = 0; sortIndex < kLimit; sortIndex++) {
            int minIndex = sortIndex;
            // Scan for the smallest distance remaining
            for (int scanIndex = sortIndex + 1; scanIndex < neighbors.length; scanIndex++) {
                if (neighbors[scanIndex].distanceValue < neighbors[minIndex].distanceValue) {
                    minIndex = scanIndex;
                }
            }
            // Swap the smallest found into the correct position
            Neighbor tempNeighbor = neighbors[sortIndex];
            neighbors[sortIndex] = neighbors[minIndex];
            neighbors[minIndex] = tempNeighbor;
        }
    }

    // Calculates the class with the highest total weight
    private static int calculateWeightedVote(Neighbor[] neighbors, int kLimit) {
        double[] classVotes = new double[OUTPUT_CLASSES];
        // Sum weights for the top k neighbors
        for (int neighborIndex = 0; neighborIndex < kLimit; neighborIndex++) {
            // Prevent division by zero
            double safeDist = Math.max(neighbors[neighborIndex].distanceValue, 0.0001);
            // Weight is inverse of distance to power 4.5
            double weight = 1.0 / Math.pow(safeDist, KNN_WEIGHT_POWER);
            // Add weight to the neighbor's class
            classVotes[neighbors[neighborIndex].labelValue] += weight;
        }
        // Return index of class with most votes
        return findMaxIndex(classVotes);
    }

    // --- ALGORITHM 3: NEURAL NETWORK ---

    // Runs the MLP Neural Network
    private static double runMLP(Dataset train, Dataset test) {
        NeuralNetwork neuralNet = new NeuralNetwork();
        // Train the model
        neuralNet.trainModel(train);
        
        int correctPredictions = 0;
        // Matrix to track actual vs predicted for analysis
        int[][] confusionMatrix = new int[OUTPUT_CLASSES][OUTPUT_CLASSES];

        // Test the model
        for (int rowIndex = 0; rowIndex < test.rowCount; rowIndex++) {
            // Normalize inputs before feeding to NN
            double[] inputs = normalizeFeatures(test.features[rowIndex]);
            int prediction = neuralNet.predict(inputs);
            
            // Log prediction in matrix
            int actual = test.labels[rowIndex];
            confusionMatrix[actual][prediction]++;

            if (prediction == actual) {
                correctPredictions++;
            }
        }
        
        // Display the confusion matrix
        printConfusionMatrix(confusionMatrix);
        return calculatePercentage(correctPredictions, test.rowCount);
    }

    // Helper to print the matrix cleanly
    private static void printConfusionMatrix(int[][] matrix) {
        System.out.println("\n[Confusion Matrix]");
        System.out.print("    ");
        for (int header = 0; header < OUTPUT_CLASSES; header++) System.out.printf("%4d", header);
        System.out.println("\n    " + "-".repeat(40));
        for (int row = 0; row < OUTPUT_CLASSES; row++) {
            System.out.printf("%4d|", row);
            for (int col = 0; col < OUTPUT_CLASSES; col++) {
                if (matrix[row][col] == 0) System.out.print("   .");
                else System.out.printf("%4d", matrix[row][col]);
            }
            System.out.println();
        }
    }

    // --- ALGORITHM 4: SVM ENSEMBLE ---

    // Runs the One-vs-One SVM Ensemble
    private static double runOneVsOneSVM(Dataset train, Dataset test) {
        // Create ensemble with RFF dimension size
        OneVsOneSVM svmEnsemble = new OneVsOneSVM(RFF_DIMENSIONS);
        // Train the ensemble
        svmEnsemble.trainEnsemble(train);
        
        int correctPredictions = 0;
        // Test the ensemble
        for (int rowIndex = 0; rowIndex < test.rowCount; rowIndex++) {
            // Use cached RFF features for speed
            double[] expandedInputs = test.rffFeatures[rowIndex];
            int prediction = svmEnsemble.votePrediction(expandedInputs);
            if (prediction == test.labels[rowIndex]) {
                correctPredictions++;
            }
        }
        return calculatePercentage(correctPredictions, test.rowCount);
    }

    // --- UTILITIES ---

    // Calculates Euclidean distance between two integer arrays
    private static double calculateEuclidean(int[] vectorA, int[] vectorB) {
        double sumSquaredDiff = 0.0;
        // Sum squared differences per pixel
        for (int featureIndex = 0; featureIndex < RAW_FEATURE_COUNT; featureIndex++) {
            double difference = vectorA[featureIndex] - vectorB[featureIndex];
            sumSquaredDiff += difference * difference;
        }
        // Return square root of sum
        return Math.sqrt(sumSquaredDiff);
    }

    // Normalizes features to range -0.5 to 0.5
    private static double[] normalizeFeatures(int[] rawFeatures) {
        double[] normalized = new double[RAW_FEATURE_COUNT];
        for (int index = 0; index < RAW_FEATURE_COUNT; index++) {
            // Divide by max value and subtract 0.5
            normalized[index] = (rawFeatures[index] / MAX_PIXEL_VALUE) - 0.5;
        }
        return normalized;
    }

    // Projects raw 64-dim features into 600-dim RFF space
    private static double[] expandFeatures(double[] rawInputs) {
        double[] newFeatures = new double[RFF_DIMENSIONS];
        // Scale factor for the approximation
        double scale = Math.sqrt(2.0 / RFF_DIMENSIONS);
        
        // Loop through each RFF dimension
        for (int rffIndex = 0; rffIndex < RFF_DIMENSIONS; rffIndex++) {
            double dotProduct = 0.0;
            // Calculate dot product with random weights
            for (int rawIndex = 0; rawIndex < RAW_FEATURE_COUNT; rawIndex++) {
                dotProduct += rawInputs[rawIndex] * rffWeights[rffIndex][rawIndex];
            }
            // Apply Cosine function (the non-linear part)
            newFeatures[rffIndex] = scale * Math.cos(dotProduct + rffBias[rffIndex]);
        }
        return newFeatures;
    }

    // Helper to calculate accuracy percentage
    private static double calculatePercentage(int correctCount, int totalCount) {
        return ((double) correctCount / totalCount) * 100.0;
    }

    // Helper to find index of max value in array
    private static int findMaxIndex(double[] array) {
        int bestIndex = -1;
        double maxValue = -1.0;
        // Loop through array
        for (int index = 0; index < array.length; index++) {
            if (array[index] > maxValue) {
                maxValue = array[index];
                bestIndex = index;
            }
        }
        return bestIndex;
    }

    // Creates an array of indices [0, 1, 2...] for shuffling
    private static int[] createShuffledIndices(int size) {
        int[] indices = new int[size];
        for (int index = 0; index < size; index++) indices[index] = index;
        return indices;
    }

    // Shuffles an array randomly using Fisher-Yates
    private static void shuffleArray(int[] array) {
        // Iterate backwards
        for (int index = array.length - 1; index > 0; index--) {
            // Pick random index
            int randomIndex = RANDOM_GENERATOR.nextInt(index + 1);
            // Swap elements
            int tempValue = array[randomIndex];
            array[randomIndex] = array[index];
            array[index] = tempValue;
        }
    }

    // Loads CSV data into Dataset object
    private static Dataset loadData(String filename) {
        ArrayList<int[]> featuresList = new ArrayList<>();
        ArrayList<Integer> labelsList = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new FileReader(filename))) {
            String lineText;
            // Read file line by line
            while ((lineText = reader.readLine()) != null) {
                parseLine(lineText, featuresList, labelsList);
            }
            System.out.println("Loaded " + filename + ": " + featuresList.size() + " rows.");
            return convertListsToDataset(featuresList, labelsList);
        } 
        catch (IOException | NumberFormatException fileException) {
            // Return null on error
            return null;
        }
    }

    // Parses a single CSV line
    private static void parseLine(String line, ArrayList<int[]> feats, ArrayList<Integer> lbls) {
        String[] parts = line.split(",");
        // Check if line length is correct
        if (parts.length == RAW_FEATURE_COUNT + 1) {
            int[] row = new int[RAW_FEATURE_COUNT];
            // Parse features
            for (int index = 0; index < RAW_FEATURE_COUNT; index++) {
                row[index] = Integer.parseInt(parts[index].trim());
            }
            // Add feature row to list
            feats.add(row);
            // Add label to list
            lbls.add(Integer.parseInt(parts[RAW_FEATURE_COUNT].trim()));
        }
    }

    // Converts Arraylists to Dataset object
    private static Dataset convertListsToDataset(ArrayList<int[]> feats, ArrayList<Integer> lbls) {
        int rowCount = feats.size();
        int[][] fArray = new int[rowCount][RAW_FEATURE_COUNT];
        int[] lArray = new int[rowCount];
        // Copy data to arrays
        for (int index = 0; index < rowCount; index++) {
            fArray[index] = feats.get(index);
            lArray[index] = lbls.get(index);
        }
        return new Dataset(fArray, lArray);
    }

    // --- CLASSES ---

    // Container for dataset
    static class Dataset {
        int[][] features;
        int[] labels;
        int rowCount;
        double[][] rffFeatures;

        Dataset(int[][] dataFeatures, int[] dataLabels) {
            features = dataFeatures;
            labels = dataLabels;
            rowCount = dataFeatures.length;
        }

        // Caches the RFF expansion for this dataset
        void cacheRFF() {
            rffFeatures = new double[rowCount][RFF_DIMENSIONS];
            // Loop through all rows
            for(int index = 0; index < rowCount; index++) {
                double[] raw = normalizeFeatures(features[index]);
                rffFeatures[index] = expandFeatures(raw);
            }
        }
    }

    // Helper class for Nearest Neighbor
    static class Neighbor {
        double distanceValue;
        int labelValue;
        Neighbor(double dist, int label) {
            distanceValue = dist;
            labelValue = label;
        }
    }

    // Simple MLP Neural Network
    static class NeuralNetwork {
        // Weights and biases
        double[][] weightsInputHidden;
        double[][] weightsHiddenOutput;
        double[] biasHidden;
        double[] biasOutput;
        // Layer activations
        double[] layerHiddenOutputs;
        double[] layerFinalOutputs;

        NeuralNetwork() {
            // Allocate memory arrays
            weightsInputHidden = new double[RAW_FEATURE_COUNT][MLP_HIDDEN_NODES];
            weightsHiddenOutput = new double[MLP_HIDDEN_NODES][OUTPUT_CLASSES];
            biasHidden = new double[MLP_HIDDEN_NODES];
            biasOutput = new double[OUTPUT_CLASSES];
            layerHiddenOutputs = new double[MLP_HIDDEN_NODES];
            layerFinalOutputs = new double[OUTPUT_CLASSES];
            // Init weights
            initializeRandomWeights();
        }

        // Fills weights with small random numbers
        private void initializeRandomWeights() {
            for (int inputIndex = 0; inputIndex < RAW_FEATURE_COUNT; inputIndex++)
                for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++)
                    weightsInputHidden[inputIndex][hiddenIndex] = RANDOM_GENERATOR.nextGaussian() * 0.1;
            
            for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++)
                for (int outputIndex = 0; outputIndex < OUTPUT_CLASSES; outputIndex++)
                    weightsHiddenOutput[hiddenIndex][outputIndex] = RANDOM_GENERATOR.nextGaussian() * 0.1;
        }

        // Main training loop
        void trainModel(Dataset data) {
            System.out.print("Training MLP");
            int[] indices = createShuffledIndices(data.rowCount);
            // Loop for number of epochs
            for (int epochIndex = 0; epochIndex < MLP_EPOCHS; epochIndex++) {
                shuffleArray(indices);
                // Loop through data
                for (int dataIndex : indices) {
                    double[] inputs = normalizeFeatures(data.features[dataIndex]);
                    performBackpropagation(inputs, data.labels[dataIndex]);
                }
                // Print dot every 20 epochs
                if (epochIndex % 20 == 0) System.out.print(".");
            }
            System.out.println(" Done.");
        }

        // Prediction method
        int predict(double[] inputs) {
            performForwardPass(inputs);
            return findMaxIndex(layerFinalOutputs);
        }

        // Forward pass calculation
        private void performForwardPass(double[] inputs) {
            // Hidden Layer
            for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++) {
                double sum = biasHidden[hiddenIndex];
                // Dot product input->hidden
                for (int inputIndex = 0; inputIndex < RAW_FEATURE_COUNT; inputIndex++) {
                    sum += inputs[inputIndex] * weightsInputHidden[inputIndex][hiddenIndex];
                }
                // ReLU Activation
                layerHiddenOutputs[hiddenIndex] = Math.max(0, sum);
            }
            // Output Layer
            double sumExp = 0.0;
            for (int outputIndex = 0; outputIndex < OUTPUT_CLASSES; outputIndex++) {
                double sum = biasOutput[outputIndex];
                // Dot product hidden->output
                for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++) {
                    sum += layerHiddenOutputs[hiddenIndex] * weightsHiddenOutput[hiddenIndex][outputIndex];
                }
                // Softmax Exponentiation
                layerFinalOutputs[outputIndex] = Math.exp(sum);
                sumExp += layerFinalOutputs[outputIndex];
            }
            // Softmax Normalization
            for (int outputIndex = 0; outputIndex < OUTPUT_CLASSES; outputIndex++) {
                layerFinalOutputs[outputIndex] /= sumExp;
            }
        }

        // Backpropagation algorithm
        private void performBackpropagation(double[] inputs, int targetLabel) {
            performForwardPass(inputs);
            // Calculate errors
            double[] outputErrors = calculateOutputErrors(targetLabel);
            double[] hiddenErrors = calculateHiddenErrors(outputErrors);
            // Update weights
            applyWeightUpdates(inputs, outputErrors, hiddenErrors);
        }

        // Calculates error at output layer
        private double[] calculateOutputErrors(int targetLabel) {
            double[] errors = new double[OUTPUT_CLASSES];
            for (int index = 0; index < OUTPUT_CLASSES; index++) {
                double target = (index == targetLabel) ? 1.0 : 0.0;
                errors[index] = layerFinalOutputs[index] - target;
            }
            return errors;
        }

        // Propagates error to hidden layer
        private double[] calculateHiddenErrors(double[] outputErrors) {
            double[] errors = new double[MLP_HIDDEN_NODES];
            for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++) {
                double sum = 0.0;
                for (int outputIndex = 0; outputIndex < OUTPUT_CLASSES; outputIndex++) {
                    sum += outputErrors[outputIndex] * weightsHiddenOutput[hiddenIndex][outputIndex];
                }
                // Derivative of ReLU (1 if active, 0 if inactive)
                errors[hiddenIndex] = sum * ((layerHiddenOutputs[hiddenIndex] > 0) ? 1 : 0);
            }
            return errors;
        }

        // Updates weights using Gradient Descent
        private void applyWeightUpdates(double[] inputs, double[] outErrs, double[] hidErrs) {
            // Update Output Weights
            for (int outputIndex = 0; outputIndex < OUTPUT_CLASSES; outputIndex++) {
                biasOutput[outputIndex] -= MLP_LEARNING_RATE * outErrs[outputIndex];
                for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++) {
                    double delta = MLP_LEARNING_RATE * outErrs[outputIndex] * layerHiddenOutputs[hiddenIndex];
                    weightsHiddenOutput[hiddenIndex][outputIndex] -= delta;
                }
            }
            // Update Hidden Weights
            for (int hiddenIndex = 0; hiddenIndex < MLP_HIDDEN_NODES; hiddenIndex++) {
                biasHidden[hiddenIndex] -= MLP_LEARNING_RATE * hidErrs[hiddenIndex];
                for (int inputIndex = 0; inputIndex < RAW_FEATURE_COUNT; inputIndex++) {
                    double delta = MLP_LEARNING_RATE * hidErrs[hiddenIndex] * inputs[inputIndex];
                    weightsInputHidden[inputIndex][hiddenIndex] -= delta;
                }
            }
        }
    }

    // Ensemble of SVMs (One-vs-One)
    static class OneVsOneSVM {
        PairwiseSVM[][] classifiers;
        int dimensions;

        OneVsOneSVM(int inputDim) {
            dimensions = inputDim;
            classifiers = new PairwiseSVM[OUTPUT_CLASSES][OUTPUT_CLASSES];
            // Initialize classifiers for all pairs
            for (int classA = 0; classA < OUTPUT_CLASSES; classA++) {
                for (int classB = classA + 1; classB < OUTPUT_CLASSES; classB++) {
                    classifiers[classA][classB] = new PairwiseSVM(dimensions);
                }
            }
        }

        // Trains all SVMs in the ensemble
        void trainEnsemble(Dataset data) {
            System.out.print("Training 1v1 Ensemble");
            int[] indices = createShuffledIndices(data.rowCount);
            
            // Loop through all unique pairs
            for (int classA = 0; classA < OUTPUT_CLASSES; classA++) {
                for (int classB = classA + 1; classB < OUTPUT_CLASSES; classB++) {
                    trainSinglePair(classifiers[classA][classB], data, indices, classA, classB);
                }
                System.out.print(".");
            }
            System.out.println(" Done.");
        }

        // Trains a single SVM pair
        private void trainSinglePair(PairwiseSVM svm, Dataset data, int[] indices, int classA, int classB) {
            for (int epoch = 0; epoch < SVM_PAIR_EPOCHS; epoch++) {
                shuffleArray(indices); 
                // Decay learning rate
                double rate = SVM_LEARNING_RATE / (1.0 + (0.001 * epoch));
                
                for (int dataIndex : indices) {
                    int label = data.labels[dataIndex];
                    // Train only on data belonging to classA or classB
                    if (label == classA || label == classB) {
                        double[] inputs = data.rffFeatures[dataIndex];
                        // Target is 1 for classA, -1 for classB
                        double target = (label == classA) ? 1.0 : -1.0;
                        svm.trainInstance(inputs, target, rate);
                    }
                }
            }
        }

        // Votes for prediction using all classifiers
        int votePrediction(double[] inputs) {
            int[] votes = new int[OUTPUT_CLASSES];
            for (int classA = 0; classA < OUTPUT_CLASSES; classA++) {
                for (int classB = classA + 1; classB < OUTPUT_CLASSES; classB++) {
                    // Get score from pairwise classifier
                    double score = classifiers[classA][classB].predictScore(inputs);
                    // Positive score votes for classA, negative for classB
                    if (score > 0) votes[classA]++; 
                    else votes[classB]++;
                }
            }
            return findMaxIndex(convertVotesToDouble(votes));
        }

        // Helper to convert vote array
        private double[] convertVotesToDouble(int[] votes) {
            double[] doubleVotes = new double[votes.length];
            for(int index = 0; index < votes.length; index++) doubleVotes[index] = votes[index];
            return doubleVotes;
        }
    }

    // Single Binary SVM Class
    static class PairwiseSVM {
        double[] weights;
        double bias;
        double[] velocityWeights;
        double velocityBias;

        PairwiseSVM(int dim) {
            weights = new double[dim];
            velocityWeights = new double[dim];
            // Initialize random weights
            for(int index = 0; index < dim; index++) {
                weights[index] = RANDOM_GENERATOR.nextGaussian() * 0.001;
            }
        }

        // SGD Training step
        void trainInstance(double[] inputs, double target, double rate) {
            double score = predictScore(inputs);
            // Hinge Loss check (Margin < 1)
            if (target * score < 1.0) {
                updateWeights(inputs, target, rate);
            } else {
                decayWeights(rate);
            }
        }

        // Update weights when error occurs
        private void updateWeights(double[] inputs, double target, double rate) {
            for (int index = 0; index < weights.length; index++) {
                // Calculate gradient
                double gradient = (SVM_REGULARIZATION * weights[index]) - (target * inputs[index]);
                // Update velocity (Momentum)
                velocityWeights[index] = (SVM_MOMENTUM * velocityWeights[index]) - (rate * gradient);
                // Update weight
                weights[index] += velocityWeights[index];
            }
            // Update bias
            velocityBias = (SVM_MOMENTUM * velocityBias) - (rate * (-target));
            bias += velocityBias;
        }

        // Decay weights when correct (Regularization only)
        private void decayWeights(double rate) {
            for (int index = 0; index < weights.length; index++) {
                double gradient = SVM_REGULARIZATION * weights[index];
                velocityWeights[index] = (SVM_MOMENTUM * velocityWeights[index]) - (rate * gradient);
                weights[index] += velocityWeights[index];
            }
        }

        // Predicts score (Dot product + bias)
        double predictScore(double[] inputs) {
            double dotProduct = bias;
            for (int index = 0; index < weights.length; index++) {
                dotProduct += inputs[index] * weights[index];
            }
            return dotProduct;
        }
    }
}