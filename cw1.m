%% Data Loading
clear;
load('cifar-10-data.mat'); % Load CIFAR-10 data file
% Convert to double and normalise
data = double(data)/255; 

%% Image Visualisation
% Select 4 random indices for visualisation
random_indices = randperm(size(data, 1), 4);

% Create a 1x4 subplot to display randomly chosen images with labels
figure;
for i = 1:4
    subplot(1, 4, i);
    img = squeeze(data(random_indices(i), :, :, :)); % Extract the image
    imagesc(img); % Display the image in normalised color
    label_index = labels(random_indices(i)) + 1;  % Adjust for MATLAB's 1-based indexing
    title(label_names{label_index}); % Set title to the class label    
    axis image; % Enforce square aspect ratio
    axis off; 
end

% Save the figure as a PNG file for the report
saveas(gcf, 'sample_images.png');

%% Class Selection
% Select 3 pseudo-random classes based on student ID as seed
rng(38864851, 'twister');
classes = randperm(10, 3);

% Preallocate arrays for selected data (18000x32x32x3) and labels (18000x1)
samples_per_class = 6000; % Each CIFAR-10 class has 6000 samples
total_samples = samples_per_class * length(classes); % 18000 samples for 3 classes
selected_data = zeros(total_samples, 32, 32, 3); % Preallocate for images
selected_labels = zeros(total_samples, 1);% Preallocate for labels

% Loop over selected classes to collect 6000 samples from each
current_position = 1;
for i = 1:length(classes)
    class = classes(i)-1; % Adjust for 0-based indexing
    class_indices = find(labels == class); % Find indices of images in this class

    % Select the first 6000 images for the current class
    selected_indices = class_indices(1:samples_per_class);
    
    % Insert selected images and labels into preallocated arrays
    selected_data(current_position:current_position+samples_per_class-1, :, :, :) = data(selected_indices, :, :, :);
    selected_labels(current_position:current_position+samples_per_class-1) = labels(selected_indices);
    
    % Update the position in the preallocated arrays
    current_position = current_position + samples_per_class;
end

%% Training and Testing Split
% Define the number of samples and set a 50% split for training and testing
num_samples = size(selected_data, 1);
train_size = num_samples / 2;

% Set random seed for reproducibility and generate randomised indices for splitting
rng(38864851, 'twister'); % Seed based on student ID
all_indices = randperm(num_samples); % Generate random indices for splitting
training_index = all_indices(1:train_size); % First half for training
testing_indices = all_indices(train_size+1:end); % Second half for testing

%% Data Format
% Reshape and extract training/testing data to meet specified format requirements
training_data = reshape(selected_data(training_index, :, :, :), [train_size, 32*32*3]);
testing_data = reshape(selected_data(testing_indices, :, :, :), [train_size, 32*32*3]);

% Map selected class numbers to the chosen classes for consistent labeling across splits
for i = 1:length(classes)
    selected_labels(selected_labels == (classes(i) - 1)) = classes(i);
end

% Split `selected_labels` into `training_labels` and `testing_labels` based on indices
training_labels = selected_labels(training_index);
testing_labels = selected_labels(testing_indices);

%% Display Class Distribution in Training and Testing Sets
% Show class distribution in the training set
disp('Training set label distribution:');
tabulate(training_labels);

% Show class distribution in the testing set
disp('Testing set label distribution :');
tabulate(testing_labels);
%% 4.1 Model Training with K-Nearest Neighbour (K-NN)
k = 1;

% K-NN with Euclidean Distance
tic;
predicted_labels_L2 = custom_knn(training_data, training_labels, testing_data, k, 'euclidean');
knnL2_time = toc;

% Calculate accuracy and generate confusion matrix for K-NN (Euclidean)
knnL2_accuracy = mean(predicted_labels_L2 == testing_labels);
knnL2_confusionmatrix = confusionmat(testing_labels, predicted_labels_L2);

% Display the Euclidean results
disp(['KNN L2 Accuracy: ', num2str(knnL2_accuracy)]);
disp(['Time taken (Euclidean): ', num2str(knnL2_time)]);

% K-NN with Cosine Distance
tic;
predicted_labels_cosine = custom_knn(training_data, training_labels, testing_data, k, 'cosine');
knnCosine_time = toc;

% Calculate accuracy and generate confusion matrix for K-NN (Cosine)
knnCosine_accuracy = mean(predicted_labels_cosine == testing_labels);
knnCosine_confusionmatrix = confusionmat(testing_labels, predicted_labels_cosine);

% Display the Cosine results
disp(['KNN Cosine Accuracy: ', num2str(knnCosine_accuracy)]);
disp(['Time taken (Cosine): ', num2str(knnCosine_time)]);

% Function definition for optimised K-NN (Euclidean and Cosine Distance)
function predicted_labels = custom_knn(train_data, train_labels, test_data, k, distance_metric)
    % Calculate distances for all test samples at once using pdist2
    dists = pdist2(test_data, train_data, distance_metric);
    
    % Sort distances and get indices of k-nearest neighbors
    [~, sorted_indices] = sort(dists, 2);
    nearest_indices = sorted_indices(:, 1:k);
    
    % Predict labels based on nearest neighbors
    nearest_labels = train_labels(nearest_indices);
    predicted_labels = mode(nearest_labels, 2); 
end

%% 4.2 Model Training with Existing Models

% SVM Model
tic;
SVMModel = fitcecoc(training_data, training_labels); % Train SVM for multiclass
SVM_predicted_labels = predict(SVMModel, testing_data); % Predict on test data
SVM_time = toc;

% Calculate accuracy and generate confusion matrix for SVM model
SVM_accuracy = mean(SVM_predicted_labels == testing_labels);
SVM_confusionmatrix = confusionmat(testing_labels, SVM_predicted_labels);

% Display SVM results
disp(['SVM Accuracy: ', num2str(SVM_accuracy)]);
disp(['Time taken (SVM): ', num2str(SVM_time)]);

% Decision Tree Model
tic;
TreeModel = fitctree(training_data, training_labels); % Train Decision Tree
Tree_predicted_labels = predict(TreeModel, testing_data); % Predict on test data
Tree_time = toc;

% Calculate accuracy and generate confusion matrix for Decision Tree model
Tree_accuracy = mean(Tree_predicted_labels == testing_labels);
Tree_confusionmatrix = confusionmat(testing_labels, Tree_predicted_labels);

% Display Decision Tree results
disp(['Decision Tree Accuracy: ', num2str(Tree_accuracy)]);
disp(['Time taken (Decision Tree): ', num2str(Tree_time)]);

%% 4.3 Confusion Matrices and Evaluation Summaries Using Actual Model Outputs

% Confusion matrix and accuracy display for K-NN (Euclidean)
figure;
confusionchart(testing_labels, predicted_labels_L2);
title(sprintf('Confusion Matrix - K-NN (Euclidean Distance), Accuracy=%.2f', knnL2_accuracy));
xlabel('Predicted Class');
ylabel('True Class');

% Confusion matrix and accuracy display for K-NN (Cosine)
figure;
confusionchart(testing_labels, predicted_labels_cosine);
title(sprintf('Confusion Matrix - K-NN (Cosine Distance), Accuracy=%.2f', knnCosine_accuracy));
xlabel('Predicted Class');
ylabel('True Class');

% Confusion matrix and accuracy display for SVM
figure;
confusionchart(testing_labels, SVM_predicted_labels);
title(sprintf('Confusion Matrix - SVM, Accuracy=%.2f', SVM_accuracy));
xlabel('Predicted Class');
ylabel('True Class');

% Confusion matrix and accuracy display for Decision Tree
figure;
confusionchart(testing_labels, Tree_predicted_labels);
title(sprintf('Confusion Matrix - Decision Tree, Accuracy=%.2f', Tree_accuracy));
xlabel('Predicted Class');
ylabel('True Class');

% Save results to a .mat file for report and analysis
save('cw1.mat', 'classes', 'training_index', 'knnL2_accuracy', 'knnCosine_accuracy', ...
    'SVM_accuracy', 'Tree_accuracy', 'knnL2_confusionmatrix', 'knnCosine_confusionmatrix', ...
    'SVM_confusionmatrix', 'Tree_confusionmatrix', 'knnL2_time', 'knnCosine_time', 'SVM_time', 'Tree_time');
