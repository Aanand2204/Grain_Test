import { getComparison, getDataset, getEvaluation, getModels } from "../services/api";
import { useAsync } from "./useAsync";

export const useModels = () => useAsync(getModels, []);
export const useDataset = () => useAsync(getDataset, []);
export const useEvaluation = () => useAsync(getEvaluation, []);
export const useComparison = () => useAsync(getComparison, []);
