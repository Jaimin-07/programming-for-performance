#ifndef WORD_COUNT_H
#define WORD_COUNT_H

#include <iostream>
#include <string>
#include <pthread.h>
#include <fstream>
#include <map>
#include <vector>
#include <queue>
#include <sstream>
#include <mutex>
#include <cctype>
#include <cstdlib>
#include <unistd.h>

using namespace std;

extern vector<string> X;
extern queue<string> Y;
extern map<string, int> Z;

extern mutex x_mtx;
extern mutex y_mtx;
extern mutex z_mtx;

extern bool all_producers_done;
extern int producers_finished;

extern int N_producers;
extern int M_consumers;

constexpr int BUFFER_SIZE = 10;

string remove_punctuation(string word);

void* producer(void* arg);
void* consumer(void* arg);

#endif