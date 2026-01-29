// Tutorial from https://rubikscode.net/2021/04/19/machine-learning-with-ml-net-nlp-with-bert/
// View onnx model layers: https://netron.app/
// See https://aka.ms/new-console-template for more information
using NLP.BERT;
using System.Text.Json;

var model = new Bert("..\\..\\..\\Assets\\Vocabulary\\vocab.txt",
                                "..\\..\\..\\Assets\\Models\\bertsquad-12.onnx");
while (true)
{
    Console.WriteLine("Enter context:");
    var context = Console.ReadLine();
    Console.WriteLine("Enter question:");
    var question = Console.ReadLine();
    var (tokens, probability) = model.Predict(context, question);

    Console.WriteLine(JsonSerializer.Serialize(new
    {
        Probability = probability,
        Tokens = tokens
    }));

    Console.WriteLine("Control X to exit, any other key to continue...");
    Console.ReadLine();
}