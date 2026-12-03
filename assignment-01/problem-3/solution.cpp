#include "solution.h"

vector<string> X;
queue<string> Y;
map<string, int> Z;

mutex x_mtx;
mutex y_mtx;
mutex z_mtx;

bool all_producers_done = false;
int producers_finished = 0;

int N_producers;
int M_consumers;

string remove_punctuation(string word) {
    string cleaned_word = "";
    for (char ch : word) {
        if (!ispunct(ch)) {
            cleaned_word += ch;
        }
    }
    return cleaned_word;
}

void* producer(void *arg)
{
    while(true)
    {
        string filename;

        x_mtx.lock();

        if(X.empty())
        {
            producers_finished++;

            if(producers_finished == N_producers)
            {
                all_producers_done = true;
            }

            x_mtx.unlock();

            return nullptr;
        }

        int index = rand() % X.size();
        filename = X[index];
        X.erase(X.begin() + index);

        x_mtx.unlock();

        ifstream file(filename);

        if(!file.is_open())
        {
            cerr << "Failed to open: " << filename << endl;
            continue;
        }

        string line;

        while(getline(file, line))
        {
            while(true)
            {
                y_mtx.lock();

                if(Y.size() < BUFFER_SIZE)
                {
                    Y.push(line);
                    y_mtx.unlock();
                    break;
                }

                y_mtx.unlock();

                usleep(100);
            }
        }

        file.close();
    }

    return nullptr;
}

void* consumer(void *arg)
{
    while(true)
    {
        string line;

        while(true)
        {
            y_mtx.lock();

            if(!Y.empty())
            {
                line = Y.front();
                Y.pop();
                y_mtx.unlock();

                break;
            }

            y_mtx.unlock();

            x_mtx.lock();
            bool done = all_producers_done;
            x_mtx.unlock();

            if(done) return nullptr;
            
            usleep(100);
        }

        string clean_line = remove_punctuation(line);

        istringstream iss(clean_line);

        string word;

        while(iss >> word)
        {
            z_mtx.lock();
            Z[word]++;
            z_mtx.unlock();
        }
    }

    return nullptr;
}

int main(int argc, char* argv[])
{
    if(argc != 4)
    {
        cout << "Usage: ./a.out <input_file> <N_producers> <M_consumers>" << endl;
        return 1;
    }

    string input_file = argv[1];

    N_producers = stoi(argv[2]);
    M_consumers = stoi(argv[3]);

    if(N_producers <= 0 || M_consumers <= 0)
    {
        cout << "Number of producers and consumers must be greater than 0" << endl;
        return 1;
    }

    vector<pthread_t> prod(N_producers);
    vector<pthread_t> cons(M_consumers);

    ifstream file(input_file);

    if(!file.is_open())
    {
        cerr << "Failed to open input file: " << input_file << endl;
        return 1;
    }

    string filepath = input_file.substr(0, input_file.find_last_of('/') + 1);

    string filename;
    while(file >> filename)
    {

        X.push_back(filepath+filename);
    }

    file.close();

    for(int i = 0; i < N_producers; i++)
    {
        pthread_create(&prod[i], nullptr, producer, nullptr);
    }

    for(int i = 0; i < M_consumers; i++)
    {
        pthread_create(&cons[i], nullptr, consumer, nullptr);
    }

    for(int i = 0; i < N_producers; i++)
    {
        pthread_join(prod[i], nullptr);
    }

    for(int i = 0; i < M_consumers; i++)
    {
        pthread_join(cons[i], nullptr);
    }

    cout << "\nWord counts:\n";

    for(auto &p : Z)
    {
        cout << p.first << " : " << p.second << endl;
    }

    return 0;
}