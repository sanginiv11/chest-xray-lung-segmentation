function scores = heldout_scores(splitFile, resultsFile)
% Summarize one original evaluation workbook on the ML test IDs.
parts = jsondecode(fileread(splitFile));
results = readtable(resultsFile, 'TextType', 'string');
ids = string(parts.test);
assert(numel(unique(ids)) == numel(ids), 'Duplicate test cases.');
assert(numel(unique(results.ImageName)) == height(results), 'Duplicate workbook rows.');
[found, rows] = ismember(ids, results.ImageName);
assert(all(found), 'Missing test cases in the evaluation workbook.');
scores = results(rows, {'ImageName', 'Dice', 'IoU'});
assert(all(isfinite([scores.Dice; scores.IoU])), 'Invalid metrics.');
fprintf('%d cases, mean Dice %.4f, mean IoU %.4f\n', ...
    height(scores), mean(scores.Dice), mean(scores.IoU));
end
