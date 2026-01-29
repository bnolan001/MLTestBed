using Microsoft.ML;
using NLP.BERT.MachineLearning.DataModel;


namespace NLP.BERT.MachineLearning
{
    public class Trainer
    {
        /// <summary>
        /// Note that we have a flag that we can use to train this model on CPU or on GPU. Finally, we fit this model to empty data. We do this, so we can load the data schema, ie. to load the model.
        /// </summary>
        private readonly MLContext _mlContext;

        public Trainer()
        {
            _mlContext = new MLContext(11);
        }

        public ITransformer BuidAndTrain(string bertModelPath, bool useGpu)
        {
            var pipeline = _mlContext.Transforms
                            .ApplyOnnxModel(modelFile: bertModelPath,
                                            outputColumnNames: new[] { "unstack:1",
                                                                       "unstack:0",
                                                                       "unique_ids:0" },
                                            inputColumnNames: new[] {"unique_ids_raw_output___9:0",
                                                                      "segment_ids:0",
                                                                      "input_mask:0",
                                                                      "input_ids:0" },
                                            gpuDeviceId: useGpu ? 0 : (int?)null);

            return pipeline.Fit(_mlContext.Data.LoadFromEnumerable(new List<BertInput>()));
        }
    }
}
